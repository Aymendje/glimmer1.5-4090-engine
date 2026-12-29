use anyhow::{ensure, Context, Result};
use glimmer_core::config::Glimmer15Config;
use glimmer_core::digest::{hash_bytes, hash_large};
use glimmer_cuda::runtime::{
    rt_kv_park_global_layer, rt_kv_park_pages_layer, rt_kv_restore_global_layer,
    rt_kv_restore_pages_layer, CudaStream, GpuBuf, PinnedHostBuf,
};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

// Legacy installations keep individual files in the root. New generations are
// immutable, and only an atomic manifest rename makes them visible on restart.
fn current_generation(dir: &Path) -> Result<Option<PathBuf>> {
    let name = match std::fs::read_to_string(dir.join("radix.current")) {
        Ok(name) => name,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    ensure!(is_generation_name(&name), "invalid snapshot generation name");
    let path = dir.join(name);
    ensure!(path.symlink_metadata()?.is_dir(), "snapshot generation is not a directory");
    Ok(Some(path))
}

fn is_generation_name(name: &str) -> bool {
    name.strip_prefix("radix-").is_some_and(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Whether `name` is a cache file this engine wrote (`radix_00.kvpaged`).
fn is_snapshot_file(name: &str) -> bool {
    name.strip_prefix("radix_")
        .and_then(|n| n.strip_suffix(".kvpaged"))
        .is_some_and(|n| n.len() >= 2 && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The saved entries in the order they were written: the most important first, and each after the one that
/// has its shared pages.
fn saved_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?.flatten().map(|e| e.path()).collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "kvpaged"));
    files.sort();
    Ok(files)
}

/// The same while it is being written.
fn is_part_file(name: &str) -> bool {
    name.strip_suffix(".part").is_some_and(|n| is_snapshot_file(&format!("{n}.kvpaged")))
}

/// Delete one generation: only files this engine writes, then the folder if that leaves it empty.
fn remove_generation(path: &Path) {
    for entry in std::fs::read_dir(path).into_iter().flatten().flatten() {
        if entry.file_name().to_str().is_some_and(|n| is_snapshot_file(n) || is_part_file(n) || n == "new-manifest") {
            let _ = std::fs::remove_file(entry.path());
        }
    }
    let _ = std::fs::remove_dir(path);
}

/// Delete what earlier runs left behind and nothing reads any more: saves that were killed half way, and
/// the loose files of versions before 2.17. Does nothing until there is a published generation.
fn remove_leftovers(dir: &Path) -> Result<()> {
    let Some(current) = current_generation(dir)? else { return Ok(()) };
    for entry in std::fs::read_dir(dir)?.flatten() {
        let (name, path) = (entry.file_name(), entry.path());
        let Some(name) = name.to_str() else { continue };
        let kind = entry.file_type()?;
        if kind.is_dir() && is_generation_name(name) && path != current {
            remove_generation(&path);
        } else if kind.is_file() && is_snapshot_file(name) {
            let _ = std::fs::remove_file(path);
        }
    }
    Ok(())
}

/// A new set of cache files. It replaces the current set as soon as its first file is complete, and each
/// further file counts once it is complete. So whatever ends the save early, nothing finished is lost.
struct Generation {
    dir: PathBuf,
    stage: PathBuf,
    name: String,
    previous: Option<PathBuf>,
    files: usize,
}

impl Generation {
    fn start(dir: &Path) -> Result<Self> {
        // A damaged pointer must not keep new sets from being saved. The next start removes what it left behind.
        let previous = current_generation(dir).unwrap_or_else(|e| {
            eprintln!("[glimmer-kv] Warning: replacing the damaged radix.current: {e:#}");
            None
        });
        let id = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let name = format!("radix-{id:032x}");
        let stage = dir.join(&name);
        std::fs::create_dir(&stage)?;
        Ok(Self { dir: dir.to_path_buf(), stage, name, previous, files: 0 })
    }

    /// Write the next file. It keeps another name until it is safely on disk.
    fn add(&mut self, write: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
        let part = self.stage.join(format!("radix_{:02}.part", self.files));
        let written = (|| {
            let mut file = File::create_new(&part)?;
            write(&mut file)?;
            file.sync_all()?;
            std::fs::rename(&part, part.with_extension("kvpaged"))?;
            File::open(&self.stage)?.sync_all()?;
            Ok(())
        })();
        if written.is_err() {
            let _ = std::fs::remove_file(&part);
            return written;
        }
        if self.files == 0 {
            self.publish()?;
        }
        self.files += 1;
        Ok(())
    }

    fn publish(&self) -> Result<()> {
        let manifest = self.stage.join("new-manifest");
        let mut file = File::create_new(&manifest)?;
        file.write_all(self.name.as_bytes())?;
        file.sync_all()?;
        File::open(&self.stage)?.sync_all()?;
        File::open(&self.dir)?.sync_all()?;
        std::fs::rename(&manifest, self.dir.join("radix.current"))?;
        // The new set is visible now, so an error here must not take it back.
        if let Err(e) = File::open(&self.dir).and_then(|d| d.sync_all()) {
            eprintln!("[glimmer-kv] Warning: the saved cache may not survive a power cut: {e}");
        }
        Ok(())
    }
}

impl Drop for Generation {
    /// Remove the set that is not the current one: the previous, or this one if none of its files is complete.
    fn drop(&mut self) {
        if self.files == 0 {
            remove_generation(&self.stage);
        } else if let Some(old) = &self.previous {
            remove_generation(old);
        }
    }
}

/// Whether `next` more bytes can be written within `limit`, at the speed of the `written` bytes so far.
fn fits_in_time(written: u64, next: u64, elapsed: Duration, limit: Duration) -> bool {
    elapsed < limit && (written == 0 || elapsed.as_secs_f64() * (1.0 + next as f64 / written as f64) <= limit.as_secs_f64())
}

pub enum SwaStorage {
    F16 {
        k_ring: GpuBuf, // [max_batch, 2, swa_ring, 128] fp16
        v_ring: GpuBuf,
    },
    Q8 {
        k_qs: GpuBuf, // [max_batch, 2, swa_ring, 128] i8
        k_sc: GpuBuf, // [max_batch, 2, swa_ring, 4] fp16
        v_qs: GpuBuf,
        v_sc: GpuBuf,
    },
}

pub struct SwaLayerKv {
    pub storage: SwaStorage,
}

pub struct GlobalLayerKv {
    pub k_qs: GpuBuf, // [2, max_ctx, 4] of uint4 (16B)
    pub k_sc: GpuBuf, // [2, max_ctx, 4] of fp16  (2B)
    pub v_qs: GpuBuf,
    pub v_sc: GpuBuf,
}

pub enum LayerKv {
    Swa(SwaLayerKv),
    Global(GlobalLayerKv),
}

/// The positions a ring buffer still holds, `start..end`. This is about what was physically written:
/// shortening the token list of a conversation does not bring overwritten rows back.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RingSpan {
    pub start: usize,
    pub end: usize,
}

impl RingSpan {
    /// Record a write of rows `pos..pos + rows` to a ring of `size` rows, including rows that are rejected
    /// later. Call it before the write: if that fails half way, the old rows are gone all the same.
    pub fn write(&mut self, pos: usize, rows: usize, size: usize) {
        if pos < self.start || pos > self.end {
            self.start = pos; // nothing before it belongs to this conversation
        }
        self.end = pos + rows;
        self.start = self.start.max(self.end.saturating_sub(size));
    }

    /// Whether the row at position `at` can be computed, which reads the `window - 1` rows before it.
    fn reaches(&self, at: usize, window: usize) -> bool {
        at <= self.end && self.start <= (at + 1).saturating_sub(window)
    }
}

/// Snapshot of an active conversation's entire hybrid KV state parked in pinned DDR4 RAM.
/// At 1M context: 3.66 GiB global + 97.5 MiB F16 (or 51.8 MiB Q8) SWA -> parks/restores in ~165 ms over PCIe 4.0 x16!
pub struct ParkedSlot {
    pub tokens: Vec<u32>,
    pub seq_len: usize,
    /// What the saved sliding-window and drafter rings hold.
    pub written: RingSpan,
    pub taps: RingSpan,
    pub global_pinned: PinnedHostBuf,
    pub swa_pinned: PinnedHostBuf,
    pub dflash_pinned: Option<PinnedHostBuf>,
    pub last_used: Instant,
}

/// Fixed-size header of a `.kvpaged` file. Followed by the tokens, the global pages, the sliding-window
/// rings and optionally the drafter's ring.
///
/// A wrong value in the cache would change replies without any error. So every section has a checksum, and
/// so has the header, which is checked before anything is believed.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SnapshotHeader {
    magic: [u8; 4],
    fingerprint: u64,
    /// `[max_ctx, swa_ring, n_global, n_swa]`
    geometry: [u64; 4],
    earliest_valid_pos: u64,
    abl_on: bool,
    n_tokens: u64,
    n_pages: u64,
    /// Leading pages that are not in this file, because an earlier file of the same set has them.
    shared_pages: u64,
    global_bytes: u64,
    swa_bytes: u64,
    /// The drafter's ring, which is optional, and the position up to which it was filled.
    dflash_bytes: u64,
    dflash_end: u64,
    /// Hash of the drafter that filled the ring.
    drafter: u64,
    /// Of the tokens, the global pages, the sliding-window rings and the drafter's ring.
    checksums: [u64; 4],
}

/// What this engine writes, and what a file must match to be read.
struct SnapshotLayout {
    magic: [u8; 4],
    fingerprint: u64,
    geometry: [u64; 4],
    page_bytes: u64,
    swa_bytes: u64,
    /// The hash and the ring size of the drafter in use.
    drafter: Option<(u64, u64)>,
}

impl SnapshotHeader {
    const FIELDS: usize = 4 + 6 * 8 + 1 + 6 * 8 + 6 * 8;
    /// The fields and their checksum.
    const LEN: usize = Self::FIELDS + 8;

    fn to_bytes(&self) -> [u8; Self::LEN] {
        let mut out = Vec::with_capacity(Self::LEN);
        out.extend(self.magic);
        out.extend(self.fingerprint.to_le_bytes());
        out.extend(self.geometry.iter().flat_map(|v| v.to_le_bytes()));
        out.extend(self.earliest_valid_pos.to_le_bytes());
        out.push(u8::from(self.abl_on));
        let sizes = [self.n_tokens, self.n_pages, self.global_bytes, self.swa_bytes, self.dflash_bytes, self.dflash_end];
        for v in sizes.into_iter().chain([self.drafter]).chain(self.checksums).chain([self.shared_pages]) {
            out.extend(v.to_le_bytes());
        }
        out.extend(hash_bytes(0, &out).to_le_bytes());
        out.try_into().expect("header size")
    }

    /// `None` if the header is damaged or from another version.
    fn from_bytes(raw: &[u8; Self::LEN]) -> Option<Self> {
        let u = |at: usize| u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
        if u(Self::FIELDS) != hash_bytes(0, &raw[..Self::FIELDS]) {
            return None;
        }
        Some(Self {
            magic: raw[..4].try_into().unwrap(),
            fingerprint: u(4),
            geometry: [u(12), u(20), u(28), u(36)],
            earliest_valid_pos: u(44),
            abl_on: raw[52] != 0,
            n_tokens: u(53),
            n_pages: u(61),
            global_bytes: u(69),
            swa_bytes: u(77),
            dflash_bytes: u(85),
            dflash_end: u(93),
            drafter: u(101),
            checksums: [u(109), u(117), u(125), u(133)],
            shared_pages: u(141),
        })
    }

    /// Check every size against the others and the real file before allocating anything from them.
    fn is_consistent(&self, file_len: u64, layout: &SnapshotLayout) -> bool {
        let page = crate::paged_kv::PAGE_SIZE as u64;
        let sizes = [Self::LEN as u64, self.global_bytes, self.swa_bytes, self.dflash_bytes];
        self.n_pages > 0
            && self.n_pages.checked_mul(page) == Some(self.n_tokens)
            && self.n_tokens <= self.geometry[0]
            && self.earliest_valid_pos <= self.n_tokens
            && self.n_pages.checked_sub(self.shared_pages).and_then(|own| own.checked_mul(layout.page_bytes))
                == Some(self.global_bytes)
            && self.swa_bytes == layout.swa_bytes
            && if self.dflash_bytes == 0 {
                self.dflash_end == 0
            } else {
                (self.n_tokens..=self.geometry[0]).contains(&self.dflash_end)
            }
            && sizes.iter().try_fold(self.n_tokens * 4, |sum: u64, &v| sum.checked_add(v)) == Some(file_len)
    }

    /// Whether the drafter in use can continue from the saved ring. Another drafter can't, even one of the
    /// same shape: it would draft from numbers that mean nothing to it.
    fn ring_fits(&self, layout: &SnapshotLayout) -> bool {
        self.dflash_bytes > 0 && layout.drafter == Some((self.drafter, self.dflash_bytes))
    }
}

/// Write one saved entry. `header` needs everything but the sizes and checksums of the sections.
fn write_snapshot(
    out: &mut impl Write,
    mut header: SnapshotHeader,
    tokens: &[u32],
    global: &[u8],
    swa: &[u8],
    ring: &[u8],
) -> Result<()> {
    let tokens: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    let sections = [tokens.as_slice(), global, swa, ring];
    [header.global_bytes, header.swa_bytes, header.dflash_bytes] = [global, swa, ring].map(|s| s.len() as u64);
    header.checksums = sections.map(hash_large);
    out.write_all(&header.to_bytes())?;
    for section in sections {
        out.write_all(section)?;
    }
    Ok(())
}

/// Read and check the header of a saved entry. `Ok(None)` if it belongs to another model, configuration or
/// version, which is normal after a change.
fn read_snapshot_header(f: &mut impl Read, file_len: u64, layout: &SnapshotLayout) -> Result<Option<SnapshotHeader>> {
    let mut raw = [0u8; SnapshotHeader::LEN];
    f.read_exact(&mut raw[..4])?;
    if raw[..4] != layout.magic {
        return Ok(None);
    }
    f.read_exact(&mut raw[4..])?;
    let header = SnapshotHeader::from_bytes(&raw).context("the header is damaged")?;
    if header.fingerprint != layout.fingerprint || header.geometry != layout.geometry {
        return Ok(None);
    }
    ensure!(header.is_consistent(file_len, layout), "the sizes do not add up");
    Ok(Some(header))
}

/// Read the sections after `header` into buffers of the right size, and check them. Returns the tokens, and
/// whether the drafter's ring is good. A damaged ring only costs draft quality, so it is left out; anything
/// else that is damaged makes the entry unusable.
fn read_snapshot_body(
    f: &mut impl Read,
    header: &SnapshotHeader,
    global: &mut [u8],
    swa: &mut [u8],
    ring: Option<&mut [u8]>,
) -> Result<(Vec<u32>, bool)> {
    let mut tokens = vec![0u8; header.n_tokens as usize * 4];
    for (i, section) in [tokens.as_mut_slice(), global, swa].into_iter().enumerate() {
        f.read_exact(section)?;
        ensure!(
            hash_large(section) == header.checksums[i],
            "the {} are damaged",
            ["tokens", "global pages", "sliding-window rings"][i]
        );
    }
    let ring_ok = ring.is_some_and(|r| f.read_exact(r).is_ok() && hash_large(r) == header.checksums[3]);
    let tokens = tokens.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    Ok((tokens, ring_ok))
}

pub struct HybridKvCache {
    pub max_ctx: usize,
    pub swa_ring: usize,
    pub max_batch: usize,
    pub swa_q8: bool,
    /// Fingerprint of model weights, tokenizer, prefill mode, and ABL configuration so
    /// incompatible disk snapshots are automatically ignored on startup. `None` until
    /// `GlimmerEngine::enable_snapshots`; without it, nothing is saved or restored.
    pub config_fingerprint: Option<u64>,
    /// The same for the drafter, whose rings are saved along with the target model's.
    pub drafter_fingerprint: Option<u64>,
    pub layers: Vec<LayerKv>,
    pub n_global: usize,
    pub n_swa: usize,
    pub total_vram_bytes: usize,

    /// Currently resident tokens in GPU KV cache (single-request CLI / legacy path).
    pub active_slot_id: String,
    pub active_tokens: Vec<u32>,
    /// What slot 0's sliding-window rings hold (same path; paged requests keep their own account).
    pub active_written: RingSpan,

    /// Multi-slot DDR4 parked sessions (keyed by slot_id) so a short request never wipes a long session!
    pub parked: HashMap<String, ParkedSlot>,
    pub max_parked_bytes: usize,
    /// Optional idle expiration TTL for parked DDR4 slots (None = never expire).
    pub slot_idle_ttl: Option<Duration>,
    /// Pre-allocated reusable pinned DDR4 SWA buffers (eliminates ~55 ms cudaHostAlloc on pause/resume!).
    swa_pinned_pool: Vec<PinnedHostBuf>,
    /// The same for the drafter's rings.
    ring_pinned_pool: Vec<PinnedHostBuf>,
    /// Buffers of each kind allocated so far, whether in a pool or in use.
    swa_allocated: usize,
    ring_allocated: usize,
    /// Size of one drafter ring (0 without a drafter).
    pub ring_bytes: usize,
}

impl HybridKvCache {
    pub fn new(
        swa_pattern: &[bool],
        max_ctx: usize,
        swa_ring: usize,
        max_batch: usize,
        swa_q8: bool,
    ) -> Result<Self> {
        let max_batch = max_batch.max(1);
        let mut layers = Vec::with_capacity(swa_pattern.len());
        let mut n_global = 0usize;
        let mut n_swa = 0usize;
        let mut total_vram_bytes = 0usize;

        let swa_f16_half = 2 * swa_ring * 128 * 2; // 2 KV heads * swa_ring * 128 * fp16
        let swa_q8_qs = 2 * swa_ring * 128;        // 2 KV heads * swa_ring * 128 * i8
        let swa_q8_sc = 2 * swa_ring * 4 * 2;      // 2 KV heads * swa_ring * 4 * fp16
        let global_qs_bytes = 2 * max_ctx * 4 * 16; // 2 KV heads * max_ctx * 4 * uint4
        let global_sc_bytes = 2 * max_ctx * 4 * 2;  // 2 KV heads * max_ctx * 4 * fp16

        for &is_swa in swa_pattern {
            if is_swa {
                if swa_q8 {
                    let k_qs = GpuBuf::alloc(swa_q8_qs * max_batch)?;
                    let k_sc = GpuBuf::alloc(swa_q8_sc * max_batch)?;
                    let v_qs = GpuBuf::alloc(swa_q8_qs * max_batch)?;
                    let v_sc = GpuBuf::alloc(swa_q8_sc * max_batch)?;
                    total_vram_bytes +=
                        k_qs.len_bytes() + k_sc.len_bytes() + v_qs.len_bytes() + v_sc.len_bytes();
                    layers.push(LayerKv::Swa(SwaLayerKv {
                        storage: SwaStorage::Q8 { k_qs, k_sc, v_qs, v_sc },
                    }));
                } else {
                    let k_ring = GpuBuf::alloc(swa_f16_half * max_batch)?;
                    let v_ring = GpuBuf::alloc(swa_f16_half * max_batch)?;
                    total_vram_bytes += k_ring.len_bytes() + v_ring.len_bytes();
                    layers.push(LayerKv::Swa(SwaLayerKv {
                        storage: SwaStorage::F16 { k_ring, v_ring },
                    }));
                }
                n_swa += 1;
            } else {
                let k_qs = GpuBuf::alloc(global_qs_bytes)?;
                let k_sc = GpuBuf::alloc(global_sc_bytes)?;
                let v_qs = GpuBuf::alloc(global_qs_bytes)?;
                let v_sc = GpuBuf::alloc(global_sc_bytes)?;
                total_vram_bytes +=
                    k_qs.len_bytes() + k_sc.len_bytes() + v_qs.len_bytes() + v_sc.len_bytes();
                layers.push(LayerKv::Global(GlobalLayerKv { k_qs, k_sc, v_qs, v_sc }));
                n_global += 1;
            }
        }

        // Pre-allocate 4 reusable pinned DDR4 SWA buffers when batching is enabled (eliminates hot-path cudaHostAlloc!).
        let swa_slot_bytes = n_swa * if swa_q8 {
            2 * (swa_q8_qs + swa_q8_sc)
        } else {
            2 * swa_f16_half
        };
        let mut swa_pinned_pool = Vec::new();
        if max_batch > 1 {
            for _ in 0..4 {
                if let Ok(b) = PinnedHostBuf::alloc(swa_slot_bytes) {
                    swa_pinned_pool.push(b);
                }
            }
        }

        eprintln!(
            "[glimmer-runtime] Allocated Hybrid KV cache: max_ctx={max_ctx}, swa_ring={swa_ring}, max_batch={max_batch} ({n_swa} SWA {} x{max_batch} slots + {n_global} Global Paged Planar-uint4) => {:.2} GiB VRAM (+{} pre-pinned DDR4 SWA pause buffers)",
            if swa_q8 { "Q8_0" } else { "F16" },
            total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            swa_pinned_pool.len()
        );

        Ok(Self {
            max_ctx,
            swa_ring,
            max_batch,
            swa_q8,
            config_fingerprint: None,
            drafter_fingerprint: None,
            layers,
            n_global,
            n_swa,
            total_vram_bytes,
            active_slot_id: "default".to_string(),
            active_tokens: Vec::new(),
            active_written: RingSpan::default(),
            parked: HashMap::new(),
            max_parked_bytes: 64 * 1024 * 1024 * 1024, // up to 64 GiB of the 128 GiB DDR4!
            slot_idle_ttl: Some(Duration::from_secs(7200)), // 2 hours default idle TTL
            swa_allocated: swa_pinned_pool.len(),
            ring_allocated: 0,
            swa_pinned_pool,
            ring_pinned_pool: Vec::new(),
            ring_bytes: 0,
        })
    }

    fn snapshot_layout(&self) -> Result<SnapshotLayout> {
        Ok(SnapshotLayout {
            magic: if self.swa_q8 { *b"GKPC" } else { *b"GKPB" },
            fingerprint: self.config_fingerprint.context("snapshots are not enabled for this engine")?,
            geometry: [self.max_ctx, self.swa_ring, self.n_global, self.n_swa].map(|v| v as u64),
            page_bytes: (self.n_global * Self::global_page_layer_bytes()) as u64,
            swa_bytes: self.swa_slot_total_bytes() as u64,
            drafter: self.drafter_fingerprint.map(|hash| (hash, self.ring_bytes as u64)),
        })
    }

    #[inline]
    pub fn swa_slot_half_bytes(&self) -> usize {
        2 * self.swa_ring * 128 * 2
    }

    #[inline]
    pub fn swa_slot_q8_qs_bytes(&self) -> usize {
        2 * self.swa_ring * 128
    }

    #[inline]
    pub fn swa_slot_q8_sc_bytes(&self) -> usize {
        2 * self.swa_ring * 4 * 2
    }

    #[inline]
    pub fn swa_layer_bytes(&self) -> usize {
        if self.swa_q8 {
            2 * (self.swa_slot_q8_qs_bytes() + self.swa_slot_q8_sc_bytes())
        } else {
            2 * self.swa_slot_half_bytes()
        }
    }

    #[inline]
    pub fn swa_slot_total_bytes(&self) -> usize {
        self.n_swa * self.swa_layer_bytes()
    }

    #[inline]
    pub fn global_page_layer_bytes() -> usize {
        // 64 tokens * 2 KV heads * (4*16B qs + 4*2B sc) * 2 (K+V) = 18,432 bytes/page/layer
        crate::paged_kv::PAGE_SIZE * 288
    }

    /// Acquire a pre-pinned DDR4 SWA buffer from the pool (0.00 ms) or allocate one on demand.
    pub fn acquire_swa_pinned(&mut self) -> Result<PinnedHostBuf> {
        if let Some(buf) = self.swa_pinned_pool.pop() {
            return Ok(buf);
        }
        self.swa_allocated = self.swa_allocated.saturating_add(1);
        PinnedHostBuf::alloc(self.swa_slot_total_bytes())
    }

    /// Allocate one more buffer for the prefix cache, up to what `entries` entries need. Returns false
    /// once there is nothing left to do.
    ///
    /// Allocating pinned memory takes tens of milliseconds and blocks the GPU thread. Doing it while the
    /// server is idle keeps that out of the way of requests.
    pub fn allocate_ahead(&mut self, entries: usize) -> bool {
        // Two more than the cache holds: a new entry is copied before an old one is given up.
        let (len, pool) = if self.swa_allocated < entries + 2 {
            self.swa_allocated += 1;
            (self.swa_slot_total_bytes(), &mut self.swa_pinned_pool)
        } else if self.ring_bytes > 0 && self.ring_allocated < entries + 2 {
            self.ring_allocated += 1;
            (self.ring_bytes, &mut self.ring_pinned_pool)
        } else {
            return false;
        };
        match PinnedHostBuf::alloc(len) {
            Ok(buf) => pool.push(buf),
            Err(e) => {
                eprintln!("[glimmer-kv] Warning: prefix cache memory will be allocated as needed: {e}");
                (self.swa_allocated, self.ring_allocated) = (usize::MAX - 1, usize::MAX - 1);
                return false;
            }
        }
        true
    }

    /// A pinned buffer for one drafter ring.
    pub fn acquire_ring_pinned(&mut self) -> Result<PinnedHostBuf> {
        if let Some(buf) = self.ring_pinned_pool.pop() {
            return Ok(buf);
        }
        self.ring_allocated = self.ring_allocated.saturating_add(1);
        PinnedHostBuf::alloc(self.ring_bytes)
    }

    /// Return a pinned buffer to its pool instead of calling `cudaFreeHost`.
    pub fn recycle_pinned(&mut self, buf: PinnedHostBuf) {
        let keep = crate::paged_kv::MAX_SWA_SNAPSHOTS + 2;
        if buf.len_bytes() == self.swa_slot_total_bytes() {
            if self.swa_pinned_pool.len() < keep {
                self.swa_pinned_pool.push(buf);
            }
        } else if buf.len_bytes() == self.ring_bytes && self.ring_pinned_pool.len() < keep {
            self.ring_pinned_pool.push(buf);
        }
    }

    /// Snapshot SWA ring of active slot `slot_idx` into a caller-provided (e.g. pooled!) pinned DDR4 buffer (~2.1–3.9 ms!).
    pub fn snapshot_swa_slot_into(
        &self,
        slot_idx: usize,
        buf: &mut PinnedHostBuf,
        stream: &CudaStream,
    ) -> Result<()> {
        ensure!(
            buf.len_bytes() == self.swa_slot_total_bytes(),
            "SWA pinned buffer size mismatch: {} != {}",
            buf.len_bytes(),
            self.swa_slot_total_bytes()
        );
        let mut dst_off = 0usize;
        let dst = buf.as_mut_slice();
        for layer in &self.layers {
            if let LayerKv::Swa(s) = layer {
                match &s.storage {
                    SwaStorage::F16 { k_ring, v_ring } => {
                        let half = self.swa_slot_half_bytes();
                        let off = slot_idx * half;
                        k_ring.copy_to_host_from_offset(off, &mut dst[dst_off..dst_off + half], stream)?;
                        dst_off += half;
                        v_ring.copy_to_host_from_offset(off, &mut dst[dst_off..dst_off + half], stream)?;
                        dst_off += half;
                    }
                    SwaStorage::Q8 { k_qs, k_sc, v_qs, v_sc } => {
                        let qb = self.swa_slot_q8_qs_bytes();
                        let sb = self.swa_slot_q8_sc_bytes();
                        let qoff = slot_idx * qb;
                        let soff = slot_idx * sb;
                        k_qs.copy_to_host_from_offset(qoff, &mut dst[dst_off..dst_off + qb], stream)?;
                        dst_off += qb;
                        k_sc.copy_to_host_from_offset(soff, &mut dst[dst_off..dst_off + sb], stream)?;
                        dst_off += sb;
                        v_qs.copy_to_host_from_offset(qoff, &mut dst[dst_off..dst_off + qb], stream)?;
                        dst_off += qb;
                        v_sc.copy_to_host_from_offset(soff, &mut dst[dst_off..dst_off + sb], stream)?;
                        dst_off += sb;
                    }
                }
            }
        }
        stream.sync()?;
        Ok(())
    }

    /// Snapshot SWA ring using the pre-allocated pinned DDR4 pool (eliminates ~55 ms cudaHostAlloc -> ~3.9 ms!).
    pub fn snapshot_swa_slot_pooled(
        &mut self,
        slot_idx: usize,
        stream: &CudaStream,
    ) -> Result<PinnedHostBuf> {
        let mut buf = self.acquire_swa_pinned()?;
        self.snapshot_swa_slot_into(slot_idx, &mut buf, stream)?;
        Ok(buf)
    }

    /// Snapshot SWA ring of active slot `slot_idx` (97.5 MiB F16 or 51.8 MiB Q8_0) into pinned DDR4 RAM (~2.1–3.9 ms!).
    pub fn snapshot_swa_slot(&self, slot_idx: usize, stream: &CudaStream) -> Result<PinnedHostBuf> {
        let mut buf = PinnedHostBuf::alloc(self.swa_slot_total_bytes())?;
        self.snapshot_swa_slot_into(slot_idx, &mut buf, stream)?;
        Ok(buf)
    }

    /// Restore a pinned DDR4 SWA snapshot into GPU slot `slot_idx` (~2.1–3.9 ms over PCIe 4.0 x16!).
    pub fn restore_swa_slot(&self, slot_idx: usize, src: &PinnedHostBuf, stream: &CudaStream) -> Result<()> {
        ensure!(
            src.len_bytes() == self.swa_slot_total_bytes(),
            "SWA snapshot size mismatch: {} != {}",
            src.len_bytes(),
            self.swa_slot_total_bytes()
        );
        let mut src_off = 0usize;
        let base = src.as_ptr() as *const u8;
        for layer in &self.layers {
            if let LayerKv::Swa(s) = layer {
                match &s.storage {
                    SwaStorage::F16 { k_ring, v_ring } => {
                        let half = self.swa_slot_half_bytes();
                        let off = slot_idx * half;
                        unsafe {
                            let sk = std::slice::from_raw_parts(base.add(src_off), half);
                            k_ring.copy_from_host_at(off, sk, stream)?;
                            src_off += half;
                            let sv = std::slice::from_raw_parts(base.add(src_off), half);
                            v_ring.copy_from_host_at(off, sv, stream)?;
                            src_off += half;
                        }
                    }
                    SwaStorage::Q8 { k_qs, k_sc, v_qs, v_sc } => {
                        let qb = self.swa_slot_q8_qs_bytes();
                        let sb = self.swa_slot_q8_sc_bytes();
                        let qoff = slot_idx * qb;
                        let soff = slot_idx * sb;
                        unsafe {
                            k_qs.copy_from_host_at(qoff, std::slice::from_raw_parts(base.add(src_off), qb), stream)?;
                            src_off += qb;
                            k_sc.copy_from_host_at(soff, std::slice::from_raw_parts(base.add(src_off), sb), stream)?;
                            src_off += sb;
                            v_qs.copy_from_host_at(qoff, std::slice::from_raw_parts(base.add(src_off), qb), stream)?;
                            src_off += qb;
                            v_sc.copy_from_host_at(soff, std::slice::from_raw_parts(base.add(src_off), sb), stream)?;
                            src_off += sb;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Copy SWA rings directly GPU-to-GPU from `src_slot` to `dst_slot` (~0.06–0.11 ms at 900 GB/s!).
    pub fn copy_swa_slot_d2d(&self, src_slot: usize, dst_slot: usize, stream: &CudaStream) -> Result<()> {
        if src_slot == dst_slot {
            return Ok(());
        }
        for layer in &self.layers {
            if let LayerKv::Swa(s) = layer {
                match &s.storage {
                    SwaStorage::F16 { k_ring, v_ring } => {
                        let half = self.swa_slot_half_bytes();
                        k_ring.copy_d2d_offsets(dst_slot * half, k_ring, src_slot * half, half, stream)?;
                        v_ring.copy_d2d_offsets(dst_slot * half, v_ring, src_slot * half, half, stream)?;
                    }
                    SwaStorage::Q8 { k_qs, k_sc, v_qs, v_sc } => {
                        let qb = self.swa_slot_q8_qs_bytes();
                        let sb = self.swa_slot_q8_sc_bytes();
                        k_qs.copy_d2d_offsets(dst_slot * qb, k_qs, src_slot * qb, qb, stream)?;
                        k_sc.copy_d2d_offsets(dst_slot * sb, k_sc, src_slot * sb, sb, stream)?;
                        v_qs.copy_d2d_offsets(dst_slot * qb, v_qs, src_slot * qb, qb, stream)?;
                        v_sc.copy_d2d_offsets(dst_slot * sb, v_sc, src_slot * sb, sb, stream)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Offload an arbitrary list of physical 64-token Global KV pages to pinned DDR4 RAM (~1.5 ms per 10K tokens!).
    pub fn park_global_pages(&self, pages: &[i32], stream: &CudaStream) -> Result<PinnedHostBuf> {
        let per_layer = pages.len() * Self::global_page_layer_bytes();
        let buf = PinnedHostBuf::alloc(per_layer * self.n_global)?;
        if pages.is_empty() {
            return Ok(buf);
        }
        let mut off = 0usize;
        for layer in &self.layers {
            if let LayerKv::Global(g) = layer {
                rt_kv_park_pages_layer(
                    stream,
                    &g.k_qs,
                    &g.k_sc,
                    &g.v_qs,
                    &g.v_sc,
                    &buf,
                    off,
                    pages,
                    self.max_ctx as i32,
                )?;
                off += per_layer;
            }
        }
        stream.sync()?;
        Ok(buf)
    }

    /// Restore previously parked Global KV pages into freshly allocated physical `pages` (~1.5 ms per 10K tokens!).
    pub fn restore_global_pages(
        &self,
        pages: &[i32],
        src: &PinnedHostBuf,
        stream: &CudaStream,
    ) -> Result<()> {
        let per_layer = pages.len() * Self::global_page_layer_bytes();
        ensure!(
            src.len_bytes() == per_layer * self.n_global,
            "Global page snapshot size mismatch: {} != {}",
            src.len_bytes(),
            per_layer * self.n_global
        );
        if pages.is_empty() {
            return Ok(());
        }
        let mut off = 0usize;
        for layer in &self.layers {
            if let LayerKv::Global(g) = layer {
                rt_kv_restore_pages_layer(
                    stream,
                    &g.k_qs,
                    &g.k_sc,
                    &g.v_qs,
                    &g.v_sc,
                    src,
                    off,
                    pages,
                    self.max_ctx as i32,
                )?;
                off += per_layer;
            }
        }
        stream.sync()?;
        Ok(())
    }

    /// Evict parked DDR4 slots idle longer than `slot_idle_ttl`, freeing pinned host RAM.
    pub fn evict_expired(&mut self) -> usize {
        let Some(ttl) = self.slot_idle_ttl else {
            return 0;
        };
        let expired: Vec<String> = self
            .parked
            .iter()
            .filter(|(_, slot)| slot.last_used.elapsed() > ttl)
            .map(|(k, _)| k.clone())
            .collect();
        let count = expired.len();
        if count > 0 {
            let mut freed_bytes = 0usize;
            for k in &expired {
                if let Some(s) = self.parked.remove(k) {
                    freed_bytes += s.global_pinned.len_bytes()
                        + s.swa_pinned.len_bytes()
                        + s.dflash_pinned.as_ref().map(|b| b.len_bytes()).unwrap_or(0);
                }
            }
            eprintln!(
                "[glimmer-kv] Evicted {count} idle parked slot(s) ({:?}, freed {:.1} MiB DDR4)",
                expired,
                freed_bytes as f64 / (1024.0 * 1024.0)
            );
        }
        count
    }

    pub fn seq_len(&self) -> usize {
        self.active_tokens.len()
    }

    pub fn clear_active(&mut self) {
        self.active_tokens.clear();
    }

    /// Announce that `rows` rows are about to be written after the active tokens.
    pub fn before_write(&mut self, rows: usize) {
        self.active_written.write(self.active_tokens.len(), rows, self.swa_ring);
    }

    fn global_layer_active_bytes(&self, seq_len: usize) -> usize {
        seq_len * 288
    }

    fn total_parked_bytes(&self) -> usize {
        self.parked
            .values()
            .map(|p| {
                p.global_pinned.len_bytes()
                    + p.swa_pinned.len_bytes()
                    + p.dflash_pinned.as_ref().map(|b| b.len_bytes()).unwrap_or(0)
            })
            .sum()
    }

    /// Park the currently active GPU KV cache (slot 0 + optional DFlash 2 ring) into pinned DDR4 RAM over PCIe 4.0 x16!
    pub fn park_active(
        &mut self,
        slot_id: &str,
        dflash: Option<&crate::dflash::DFlash2Drafter>,
        stream: &CudaStream,
    ) -> Result<f64> {
        let seq_len = self.active_tokens.len();
        if seq_len == 0 {
            return Ok(0.0);
        }
        let t0 = Instant::now();

        let g_per_layer = self.global_layer_active_bytes(seq_len);
        let g_total = g_per_layer * self.n_global;
        let s_total = self.swa_slot_total_bytes();
        let d_total = dflash.map(|d| d.ring_total_bytes()).unwrap_or(0);

        self.parked.remove(slot_id);
        while self.total_parked_bytes() + g_total + s_total + d_total > self.max_parked_bytes {
            let oldest = self
                .parked
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone());
            match oldest {
                Some(k) => { self.parked.remove(&k); }
                None => break,
            }
        }

        let global_pinned = PinnedHostBuf::alloc(g_total)?;
        let mut g_off = 0usize;
        for layer in &self.layers {
            if let LayerKv::Global(g) = layer {
                rt_kv_park_global_layer(
                    stream,
                    &g.k_qs,
                    &g.k_sc,
                    &g.v_qs,
                    &g.v_sc,
                    &global_pinned,
                    g_off,
                    seq_len as i32,
                    self.max_ctx as i32,
                )?;
                g_off += g_per_layer;
            }
        }
        let swa_pinned = self.snapshot_swa_slot(0, stream)?;
        let dflash_pinned = match dflash {
            Some(df) => Some(df.park_rings(stream)?),
            None => None,
        };
        stream.sync()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        self.parked.insert(
            slot_id.to_string(),
            ParkedSlot {
                tokens: self.active_tokens.clone(),
                seq_len,
                written: self.active_written,
                taps: dflash.map(|d| d.solo_taps()).unwrap_or_default(),
                global_pinned,
                swa_pinned,
                dflash_pinned,
                last_used: Instant::now(),
            },
        );
        Ok(ms)
    }

    /// Restore a parked DDR4 KV slot (+ optional DFlash 2 ring) back into GPU slot 0 over PCIe 4.0 x16!
    pub fn restore_slot(
        &mut self,
        slot_id: &str,
        dflash: Option<&mut crate::dflash::DFlash2Drafter>,
        stream: &CudaStream,
    ) -> Result<f64> {
        let t0 = Instant::now();
        ensure!(self.parked.contains_key(slot_id), "no parked KV slot `{slot_id}`");
        // If a copy below fails, slot 0 holds a mix of two conversations. Neither may be continued then.
        self.clear_active();
        let (seq_len, swa_ptr, dflash_ptr) = {
            let slot = self
                .parked
                .get(slot_id)
                .with_context(|| format!("no parked KV slot `{slot_id}`"))?;
            let seq_len = slot.seq_len;
            ensure!(seq_len <= self.max_ctx, "parked seq_len {seq_len} > max_ctx {}", self.max_ctx);
            let g_per_layer = seq_len * 288;
            let mut g_off = 0usize;
            for layer in &self.layers {
                if let LayerKv::Global(g) = layer {
                    rt_kv_restore_global_layer(
                        stream,
                        &g.k_qs,
                        &g.k_sc,
                        &g.v_qs,
                        &g.v_sc,
                        &slot.global_pinned,
                        g_off,
                        seq_len as i32,
                        self.max_ctx as i32,
                    )?;
                    g_off += g_per_layer;
                }
            }
            (
                seq_len,
                &slot.swa_pinned as *const PinnedHostBuf,
                slot.dflash_pinned.as_ref().map(|b| b as *const PinnedHostBuf),
            )
        };
        let _ = seq_len;
        unsafe {
            self.restore_swa_slot(0, &*swa_ptr, stream)?;
            if let (Some(df), Some(df_ptr)) = (dflash, dflash_ptr) {
                df.restore_solo_rings(&*df_ptr, self.parked[slot_id].taps, stream)?;
            }
        }
        stream.sync()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        let slot_mut = self.parked.get_mut(slot_id).unwrap();
        slot_mut.last_used = Instant::now();
        self.active_slot_id = slot_id.to_string();
        self.active_tokens = slot_mut.tokens.clone();
        self.active_written = slot_mut.written;
        Ok(ms)
    }

    /// How much of `prompt` can be taken from a slot with the tokens `cached`, whose sliding-window rings
    /// hold `written`. At least one token is left to compute, since the reply needs its scores.
    pub fn safe_prefix_len(&self, cached: &[u32], written: RingSpan, prompt: &[u32]) -> usize {
        let common = cached.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let len = common.min(prompt.len().saturating_sub(1));
        if written.reaches(len, Glimmer15Config::DEFAULT.swa_window) { len } else { 0 }
    }

    /// Save up to `max_entries` cached prefixes to `dir`, so that they survive a restart. The most important
    /// ones come first, because the disk may be too slow for all of them within `limit`. Returns how many
    /// were saved. See `SnapshotHeader` for the format (`GKPB`, or `GKPC` with Q8 rings).
    pub fn save_paged_radix_to_dir(
        &self,
        pool: &crate::paged_kv::PagedKvPool,
        dir: &Path,
        max_entries: usize,
        limit: Duration,
        stream: &CudaStream,
    ) -> Result<usize> {
        let layout = self.snapshot_layout()?;
        std::fs::create_dir_all(dir)?;
        let snaps = pool.export_intact_snapshots(max_entries);
        if snaps.is_empty() { return Ok(0); }
        let (t0, wanted, mut bytes_written) = (Instant::now(), snaps.len(), 0);
        let mut set = Generation::start(dir)?;
        let mut saved: Vec<&crate::paged_kv::SwaPrefixSnapshot> = Vec::new();
        for (snap, pages) in snaps {
            // Pages that this set has already are not written again. For a few pages that is not worth it,
            // because this file then depends on the other one.
            let common = saved.iter().map(|s| s.common_pages(&snap.page_hashes)).max();
            let shared = common.filter(|n| 2 * n > pages.len()).unwrap_or(0);
            let ring = snap.dflash_pinned.as_ref().zip(self.drafter_fingerprint);
            let size = (pages.len() - shared) as u64 * layout.page_bytes + layout.swa_bytes
                + ring.map_or(0, |(buf, _)| buf.len_bytes() as u64);
            if !fits_in_time(bytes_written, size, t0.elapsed(), limit) { continue; }
            let written = self.park_global_pages(&pages[shared..], stream).and_then(|global| {
                let bytes = |buf: &PinnedHostBuf| unsafe {
                    std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len_bytes())
                };
                let header = SnapshotHeader {
                    magic: layout.magic,
                    fingerprint: layout.fingerprint,
                    geometry: layout.geometry,
                    earliest_valid_pos: snap.earliest_valid_pos as u64,
                    abl_on: snap.abl_on,
                    n_tokens: snap.tokens.len() as u64,
                    n_pages: pages.len() as u64,
                    shared_pages: shared as u64,
                    dflash_end: ring.map_or(0, |_| snap.dflash_end) as u64,
                    drafter: ring.map_or(0, |(_, hash)| hash),
                    // Filled in by `write_snapshot`.
                    global_bytes: 0,
                    swa_bytes: 0,
                    dflash_bytes: 0,
                    checksums: [0; 4],
                };
                let ring = ring.map_or(&[][..], |(buf, _)| bytes(buf));
                set.add(|f| write_snapshot(f, header, &snap.tokens, bytes(&global), bytes(&snap.swa_pinned), ring))
            });
            match written {
                Ok(()) => {
                    saved.push(snap);
                    bytes_written += size;
                }
                Err(e) if saved.is_empty() => return Err(e),
                Err(e) => {
                    eprintln!("[glimmer-kv] Warning: could not save all of the cache: {e:#}");
                    break;
                }
            }
        }
        eprintln!(
            "[glimmer-kv] Saved {} of {wanted} cached prefixes ({:.1} GB) to {} in {:.1} s",
            saved.len(),
            bytes_written as f64 / 1e9,
            dir.display(),
            t0.elapsed().as_secs_f64()
        );
        Ok(saved.len())
    }

    /// Load one saved entry into `pool`. `Ok(false)` if it isn't for this engine or doesn't fit any more.
    fn load_snapshot(
        &mut self,
        path: &Path,
        layout: &SnapshotLayout,
        pool: &mut crate::paged_kv::PagedKvPool,
        stream: &CudaStream,
    ) -> Result<bool> {
        let mut f = std::fs::File::open(path)?;
        let file_len = f.metadata()?.len();
        let Some(header) = read_snapshot_header(&mut f, file_len, layout)? else { return Ok(false) };
        let (n_pages, shared) = (header.n_pages as usize, header.shared_pages as usize);
        // The files come in order of importance: a later one must not push out an earlier one.
        if pool.free_page_count() < n_pages - shared {
            return Ok(false);
        }
        let mut global = PinnedHostBuf::alloc(header.global_bytes as usize)?;
        let mut swa = self.acquire_swa_pinned()?;
        // Without the ring the entry is still worth loading: the drafter then starts from what follows.
        let mut ring = if header.ring_fits(layout) { self.acquire_ring_pinned().ok() } else { None };
        // Everything is checked before the GPU or the pool sees any of it.
        let body = read_snapshot_body(
            &mut f, &header, global.as_mut_slice(), swa.as_mut_slice(), ring.as_mut().map(|r| r.as_mut_slice()),
        );
        let (tokens, ring_ok) = match body {
            Ok(body) => body,
            Err(e) => {
                ring.into_iter().chain([swa]).for_each(|buf| self.recycle_pinned(buf));
                return Err(e);
            }
        };
        if !ring_ok {
            ring.take().into_iter().for_each(|buf| self.recycle_pinned(buf));
        }
        let restored = (|| {
            // An earlier file may have been skipped or damaged.
            let Some(mut pages) = pool.pin_cached_pages(&tokens[..shared * crate::paged_kv::PAGE_SIZE], header.abl_on)
            else { return Ok(None) };
            let own = pool.alloc_pages(n_pages - shared).inspect_err(|_| pool.release_pages(&pages))?;
            pages.extend(&own);
            self.restore_global_pages(&own, &global, stream).inspect_err(|_| pool.release_pages(&pages))?;
            Ok(Some(pages))
        })();
        let pages = match restored {
            Ok(Some(pages)) => pages,
            other => {
                ring.into_iter().chain([swa]).for_each(|buf| self.recycle_pinned(buf));
                return other.map(|_| false);
            }
        };
        let dflash_end = if ring.is_some() { header.dflash_end as usize } else { 0 };
        let unused = pool.register_prefix_full(
            &tokens, &pages, swa, None, ring, header.earliest_valid_pos as usize, header.abl_on, &[],
        );
        pool.set_dflash_end(&tokens, header.abl_on, dflash_end);
        unused.into_iter().for_each(|b| self.recycle_pinned(b));
        pool.release_pages(&pages); // ref_count=0 so cached & evictable!
        Ok(true)
    }

    /// Reload persisted `.kvpaged` Radix+SWA snapshots directly into `PagedKvPool` on startup!
    /// Files of other versions, models or settings are left alone; damaged ones are reported and skipped.
    pub fn load_paged_radix_from_dir(
        &mut self,
        pool: &mut crate::paged_kv::PagedKvPool,
        dir: &Path,
        stream: &CudaStream,
    ) -> Result<usize> {
        if !dir.is_dir() {
            return Ok(0);
        }
        let layout = self.snapshot_layout()?;
        let t0 = Instant::now();
        let mut loaded = 0usize;
        if let Err(e) = remove_leftovers(dir) {
            eprintln!("[glimmer-kv] Warning: could not remove old cache files: {e}");
        }
        let files = saved_files(&current_generation(dir)?.unwrap_or_else(|| dir.to_owned()))?;
        for path in &files {
            match self.load_snapshot(path, &layout, pool, stream) {
                Ok(true) => loaded += 1,
                Ok(false) => {}
                Err(e) => eprintln!("[glimmer-kv] Ignoring saved cache {}: {e:#}", path.display()),
            }
        }
        if !files.is_empty() {
            eprintln!(
                "[glimmer-kv] Restored {loaded} of {} cached prefixes from {} in {:.1} ms",
                files.len(),
                dir.display(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(loaded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ring buffer that remembers which position each row belongs to.
    #[derive(Clone)]
    struct Slot {
        rows: Vec<Option<usize>>,
        tokens: Vec<u32>,
        span: RingSpan,
    }

    impl Slot {
        fn new(ring: usize) -> Self {
            Self { rows: vec![None; ring], tokens: Vec::new(), span: RingSpan::default() }
        }

        /// Write `tokens`, then `rejected` more rows that are not kept.
        fn write(&mut self, tokens: &[u32], rejected: usize) {
            let (pos, n, ring) = (self.tokens.len(), tokens.len() + rejected, self.rows.len());
            self.span.write(pos, n, ring);
            for p in pos..pos + n {
                self.rows[p % ring] = Some(p);
            }
            self.tokens.extend_from_slice(tokens);
        }

        /// Whether every row that the token at position `at` attends to is still there.
        fn can_continue(&self, at: usize) -> bool {
            ((at + 1).saturating_sub(2048)..at).all(|p| self.rows[p % self.rows.len()] == Some(p))
        }
    }

    #[test]
    fn a_second_rewind_does_not_reuse_overwritten_rows() {
        let kv = HybridKvCache::new(&[], 8192, 2560, 1, false).unwrap();
        let mut slot = Slot::new(2560);
        slot.write(&vec![0; 4096], 0);
        let prompt = |same: usize, last: u32| [vec![0; same], vec![last]].concat();
        let hit = kv.safe_prefix_len(&slot.tokens, slot.span, &prompt(3696, 1));
        assert_eq!(hit, 3696);
        slot.tokens.truncate(hit);
        slot.write(&[1], 0);
        assert_eq!(slot.span, RingSpan { start: 1536, end: 3697 }, "rewinding brings no row back");
        assert_eq!(kv.safe_prefix_len(&slot.tokens, slot.span, &prompt(3296, 2)), 0, "287 rows are missing");
        // Position 1536 is the oldest one left, so 3583 is the first token that can still be computed.
        assert_eq!(kv.safe_prefix_len(&slot.tokens, slot.span, &prompt(3583, 2)), 3583);
        assert_eq!(kv.safe_prefix_len(&slot.tokens, slot.span, &prompt(3582, 2)), 0);
        // The same prompt again: its last token is computed once more.
        let again = slot.tokens.clone();
        assert_eq!(kv.safe_prefix_len(&slot.tokens, slot.span, &again), 3696);
        assert_eq!(kv.safe_prefix_len(&slot.tokens, slot.span, &[]), 0);
    }

    #[test]
    fn reuse_matches_what_the_ring_really_holds() {
        let mut rng = 0x5EEDu64;
        let mut below = |n: usize| {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (rng >> 33) as usize % n
        };
        let (mut hits, mut misses) = (0, 0);
        for ring in [2048, 2049, 2064, 2560, 3072] {
            let kv = HybridKvCache::new(&[], 16_384, ring, 1, false).unwrap();
            // Conversations share a prefix of zeros, so that prompts rewind to all kinds of places.
            let mut slots = [Slot::new(ring), Slot::new(ring)]; // one active, one parked
            for turn in 0..400u32 {
                let same = below(6000);
                let prompt: Vec<u32> = [vec![0; same], vec![turn + 1; 1 + below(40)]].concat();
                if below(4) == 0 {
                    slots.swap(0, 1);
                }
                let slot = &mut slots[0];
                let hit = kv.safe_prefix_len(&slot.tokens, slot.span, &prompt);
                let common = slot.tokens.iter().zip(&prompt).take_while(|(a, b)| a == b).count();
                let best = common.min(prompt.len() - 1);
                assert_eq!(hit, if slot.can_continue(best) { best } else { 0 }, "ring {ring}, turn {turn}");
                *(if hit > 0 { &mut hits } else { &mut misses }) += 1;
                slot.tokens.truncate(hit);
                for chunk in prompt[hit..].chunks(512) {
                    slot.write(chunk, 0);
                }
                for _ in 0..below(6) {
                    let kept = 1 + below(16);
                    slot.write(&vec![0; kept], below(17 - kept)); // a speculative step
                }
            }
        }
        assert!(hits > 200 && misses > 200, "{hits} hits, {misses} misses");
    }

    const RING: u64 = 77;

    fn layout() -> SnapshotLayout {
        SnapshotLayout {
            magic: *b"GKPB",
            fingerprint: 0x1234,
            geometry: [1 << 20, 2560, 13, 39],
            page_bytes: 1000,
            swa_bytes: 500,
            drafter: Some((0xD4AF, RING)),
        }
    }

    /// A saved entry of three pages, with or without the drafter's ring.
    fn saved(with_ring: bool) -> Vec<u8> {
        saved_after(with_ring, 0)
    }

    /// The same, if an earlier file has the first `shared` pages.
    fn saved_after(with_ring: bool, shared: usize) -> Vec<u8> {
        let l = layout();
        let header = SnapshotHeader {
            magic: l.magic, fingerprint: l.fingerprint, geometry: l.geometry, earliest_valid_pos: 64, abl_on: true,
            n_tokens: 192, n_pages: 3, shared_pages: shared as u64, global_bytes: 0, swa_bytes: 0, dflash_bytes: 0,
            dflash_end: if with_ring { 200 } else { 0 }, drafter: if with_ring { 0xD4AF } else { 0 }, checksums: [0; 4],
        };
        let fill = |n: usize, seed: usize| (0..n).map(|i| (i * 31 + seed) as u8).collect::<Vec<u8>>();
        let mut out = Vec::new();
        let ring = if with_ring { fill(RING as usize, 3) } else { Vec::new() };
        write_snapshot(&mut out, header, &(0..192).collect::<Vec<u32>>(), &fill(3000 - 1000 * shared, 1), &fill(500, 2), &ring).unwrap();
        out
    }

    /// The tokens and whether the drafter's ring came back; `Ok(None)` if the file is for another engine.
    fn load(file: &[u8], layout: &SnapshotLayout) -> Result<Option<(Vec<u32>, bool)>> {
        let mut f = file;
        let Some(header) = read_snapshot_header(&mut f, file.len() as u64, layout)? else { return Ok(None) };
        let (mut global, mut swa) = (vec![0; header.global_bytes as usize], vec![0; header.swa_bytes as usize]);
        let mut ring = header.ring_fits(layout).then(|| vec![0; header.dflash_bytes as usize]);
        let (tokens, ring_ok) = read_snapshot_body(&mut f, &header, &mut global, &mut swa, ring.as_deref_mut())?;
        assert_eq!((global[7], swa[7]), ((7 * 31 + 1) as u8, (7 * 31 + 2) as u8));
        assert_eq!((header.earliest_valid_pos, header.abl_on), (64, true));
        Ok(Some((tokens, ring_ok)))
    }

    #[test]
    fn saved_entries_survive_the_round_trip_and_nothing_damaged_does() {
        let tokens: Vec<u32> = (0..192).collect();
        for with_ring in [true, false] {
            let good = saved(with_ring);
            assert_eq!(load(&good, &layout()).unwrap(), Some((tokens.clone(), with_ring)));
            for len in 0..good.len() {
                assert!(load(&good[..len], &layout()).is_err(), "cut off after {len} bytes");
            }
            // One changed bit, anywhere. The length stays the same, so only the content gives it away.
            let ring_at = good.len() - if with_ring { RING as usize } else { 0 };
            for at in 0..good.len() {
                let mut bad = good.clone();
                bad[at] ^= 1 << (at % 8);
                let got = load(&bad, &layout());
                match at {
                    0..4 => assert_eq!(got.unwrap(), None, "another version"),
                    _ if at >= ring_at => assert_eq!(got.unwrap(), Some((tokens.clone(), false)), "ring, byte {at}"),
                    _ => assert!(got.is_err(), "byte {at}"),
                }
            }
        }
    }

    #[test]
    fn pages_of_an_earlier_file_are_left_out() {
        for shared in 0..=3 {
            let file = saved_after(true, shared);
            assert_eq!(saved(true).len() - file.len(), 1000 * shared);
            let header = read_snapshot_header(&mut &file[..], file.len() as u64, &layout()).unwrap().unwrap();
            assert_eq!((header.n_pages, header.shared_pages, header.global_bytes), (3, shared as u64, 3000 - 1000 * shared as u64));
        }
    }

    #[test]
    fn saved_entries_are_only_used_by_the_engine_they_fit() {
        let (good, tokens) = (saved(true), (0..192).collect::<Vec<u32>>());
        let with = |change: fn(&mut SnapshotLayout)| {
            let mut l = layout();
            change(&mut l);
            load(&good, &l)
        };
        // Another drafter, of the same shape or not, or none: the target model's part is still good.
        for other in [Some((0xBEEF, RING)), Some((0xD4AF, RING + 1)), None] {
            let mut l = layout();
            l.drafter = other;
            assert_eq!(load(&good, &l).unwrap(), Some((tokens.clone(), false)), "{other:?}");
        }
        assert_eq!(with(|l| l.fingerprint ^= 1).unwrap(), None);
        assert_eq!(with(|l| l.geometry[1] = 2048).unwrap(), None);
        assert_eq!(with(|l| l.magic = *b"GKPC").unwrap(), None);
        assert!(with(|l| l.swa_bytes = 501).is_err());
        assert!(with(|l| l.page_bytes = 1001).is_err());
        for old in [b"GKP5", b"GKP7", b"GKP8", b"GKP9"] {
            let mut file = good.clone();
            file[..4].copy_from_slice(old);
            assert_eq!(load(&file, &layout()).unwrap(), None, "older versions are ignored, not misread");
        }
    }

    #[test]
    fn impossible_sizes_are_refused_even_with_a_valid_checksum() {
        let good = saved(true);
        let header = SnapshotHeader::from_bytes(good[..SnapshotHeader::LEN].try_into().unwrap()).unwrap();
        let len = good.len() as u64;
        assert!(header.is_consistent(len, &layout()));
        let changes: [fn(&mut SnapshotHeader, u64); 8] = [
            |h, v| h.n_tokens = v, |h, v| h.n_pages = v, |h, v| h.global_bytes = v, |h, v| h.swa_bytes = v,
            |h, v| h.dflash_bytes = v, |h, v| h.dflash_end = v, |h, v| h.earliest_valid_pos = v,
            |h, v| h.shared_pages = v,
        ];
        for (i, change) in changes.into_iter().enumerate() {
            for v in [u64::MAX, u64::MAX / 4, 1 << 40, 1 << 20 | 1] {
                let mut bad = header.clone();
                change(&mut bad, v);
                assert!(!bad.is_consistent(len, &layout()), "field {i} = {v}");
            }
        }
    }
}

#[cfg(test)]
fn add_file(set: &mut Generation, content: &str) -> Result<()> {
    set.add(|f| Ok(f.write_all(content.as_bytes())?))
}

#[test]
fn startup_removes_leftovers_but_nothing_else() {
    let dir = std::env::temp_dir().join(format!("glimmer-leftovers-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let touch = |name: &str| std::fs::write(dir.join(name), "x").unwrap();
    let killed = dir.join(format!("radix-{:032x}", 7));
    std::fs::create_dir(&killed).unwrap();
    std::fs::write(killed.join("radix_00.kvpaged"), "whole").unwrap();
    std::fs::write(killed.join("radix_01.part"), "half").unwrap();
    for name in ["radix_00.kvpaged", "notes.txt", "radix_ab.kvpaged"] {
        touch(name);
    }
    // Without a published generation the loose files may be the only cache there is.
    remove_leftovers(&dir).unwrap();
    assert!(killed.exists() && dir.join("radix_00.kvpaged").exists());

    add_file(&mut Generation::start(&dir).unwrap(), "ok").unwrap();
    remove_leftovers(&dir).unwrap();
    assert!(!killed.exists() && !dir.join("radix_00.kvpaged").exists());
    assert!(dir.join("notes.txt").exists() && dir.join("radix_ab.kvpaged").exists());
    let current = current_generation(&dir).unwrap().unwrap();
    assert_eq!(std::fs::read(current.join("radix_00.kvpaged")).unwrap(), b"ok");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_damaged_pointer_is_replaced_by_the_next_save() {
    let dir = std::env::temp_dir().join(format!("glimmer-pointer-{}", std::process::id()));
    for text in [format!("radix-{:032x}", 1), "radix-1\n".to_string(), String::new()] {
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        add_file(&mut Generation::start(&dir).unwrap(), "old").unwrap();
        let old = current_generation(&dir).unwrap().unwrap();
        std::fs::write(dir.join("radix.current"), &text).unwrap();
        assert!(current_generation(&dir).is_err() && remove_leftovers(&dir).is_err(), "{text:?}");
        assert!(old.exists(), "nothing is deleted while it is unclear which set counts");

        add_file(&mut Generation::start(&dir).unwrap(), "new").unwrap();
        let new = current_generation(&dir).unwrap().unwrap();
        assert_eq!(std::fs::read(new.join("radix_00.kvpaged")).unwrap(), b"new");
        remove_leftovers(&dir).unwrap();
        assert!(!old.exists() && new.exists());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn an_interrupted_save_keeps_every_complete_file() {
    let dir = std::env::temp_dir().join(format!("glimmer-publish-{}-{}",
        std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir(&dir).unwrap();
    let unrelated = dir.join("unrelated.kvpaged");
    std::fs::write(&unrelated, "legacy").unwrap();
    let current = || current_generation(&dir).unwrap();
    let files = || {
        let mut names: Vec<_> = std::fs::read_dir(current().unwrap()).unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    };
    let disk_full = |f: &mut File| -> Result<()> {
        f.write_all(b"half")?;
        Err(std::io::Error::from_raw_os_error(28).into())
    };
    assert!(current().is_none());
    add_file(&mut Generation::start(&dir).unwrap(), "first").unwrap();
    let old = current().unwrap();

    // Nothing complete: the previous set stays, and nothing else is left.
    let mut set = Generation::start(&dir).unwrap();
    assert!(set.add(disk_full).is_err());
    drop(set);
    assert_eq!(current().unwrap(), old);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 3, "the old set, its manifest and the unrelated file");

    // Two complete files, then the disk is full. They count from the moment they are complete, even if the
    // process is killed and never gets to clean up.
    let mut set = Generation::start(&dir).unwrap();
    add_file(&mut set, "voice").unwrap();
    assert_ne!(current().unwrap(), old);
    assert_eq!(files(), ["radix_00.kvpaged"]);
    add_file(&mut set, "chat").unwrap();
    assert!(set.add(disk_full).is_err());
    assert_eq!(files(), ["radix_00.kvpaged", "radix_01.kvpaged"]);
    for i in 2..12 { add_file(&mut set, &i.to_string()).unwrap(); }
    drop(set);
    // They are read in the order they were written, however the disk lists them.
    let read: Vec<_> = saved_files(&current().unwrap()).unwrap().iter().map(|p| std::fs::read_to_string(p).unwrap()).collect();
    assert_eq!(read, ["voice", "chat", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]);
    assert!(!old.exists() && unrelated.exists());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_file_is_only_started_if_it_can_be_finished() {
    let (limit, s) = (Duration::from_secs(17), Duration::from_secs_f64);
    assert!(fits_in_time(0, 1 << 40, s(0.0), limit), "nothing is known about the disk yet");
    // 200 MB took one second.
    assert!(fits_in_time(200, 800, s(1.0), limit));
    assert!(fits_in_time(200, 3200, s(1.0), limit));
    assert!(!fits_in_time(200, 3201, s(1.0), limit));
    assert!(!fits_in_time(200, 0, s(17.0), limit));
}
