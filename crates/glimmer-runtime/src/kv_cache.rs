use anyhow::{ensure, Context, Result};
use glimmer_cuda::runtime::{
    rt_kv_park_global_layer, rt_kv_park_pages_layer, rt_kv_restore_global_layer,
    rt_kv_restore_pages_layer, CudaStream, GpuBuf, PinnedHostBuf,
};
use std::collections::HashMap;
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

/// Delete one generation: only files this engine writes, then the folder if that leaves it empty.
fn remove_generation(path: &Path) {
    for entry in std::fs::read_dir(path).into_iter().flatten().flatten() {
        if entry.file_name().to_str().is_some_and(|n| is_snapshot_file(n) || n == "new-manifest") {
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

fn publish_generation(dir: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    use std::fs::{self, File};
    let previous = current_generation(dir)?;
    let id = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let name = format!("radix-{id:032x}");
    let stage = dir.join(&name);
    fs::create_dir(&stage)?;
    let manifest = stage.join("new-manifest");
    let result = (|| -> Result<()> {
        write(&stage)?;
        let mut file = File::create_new(&manifest)?;
        file.write_all(name.as_bytes())?;
        file.sync_all()?;
        File::open(&stage)?.sync_all()?;
        File::open(dir)?.sync_all()?;
        fs::rename(&manifest, dir.join("radix.current"))?;
        Ok(())
    })();
    if let Err(e) = result {
        let _ = fs::remove_dir_all(&stage);
        return Err(e);
    }
    // Never roll back a visible generation, even on a late sync error.
    File::open(dir)?.sync_all()?;
    if let Some(old) = previous {
        remove_generation(&old);
    }
    Ok(())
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

/// Snapshot of an active conversation's entire hybrid KV state parked in pinned DDR4 RAM.
/// At 1M context: 3.66 GiB global + 97.5 MiB F16 (or 51.8 MiB Q8) SWA -> parks/restores in ~165 ms over PCIe 4.0 x16!
pub struct ParkedSlot {
    pub tokens: Vec<u32>,
    pub seq_len: usize,
    pub global_pinned: PinnedHostBuf,
    pub swa_pinned: PinnedHostBuf,
    pub dflash_pinned: Option<PinnedHostBuf>,
    pub last_used: Instant,
}

/// Fixed-size header of a `.kvpaged` file. Followed by the tokens, the global pages and the SWA ring.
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
    global_bytes: u64,
    swa_bytes: u64,
    /// The drafter's ring, which is optional, and the position up to which it was filled.
    dflash_bytes: u64,
    dflash_end: u64,
}

impl SnapshotHeader {
    const LEN: usize = 4 + 6 * 8 + 1 + 6 * 8;

    fn to_bytes(&self) -> [u8; Self::LEN] {
        let mut out = Vec::with_capacity(Self::LEN);
        out.extend(self.magic);
        out.extend(self.fingerprint.to_le_bytes());
        out.extend(self.geometry.iter().flat_map(|v| v.to_le_bytes()));
        out.extend(self.earliest_valid_pos.to_le_bytes());
        out.push(u8::from(self.abl_on));
        let sizes = [self.n_tokens, self.n_pages, self.global_bytes, self.swa_bytes, self.dflash_bytes, self.dflash_end];
        for v in sizes {
            out.extend(v.to_le_bytes());
        }
        out.try_into().expect("header size")
    }

    fn from_bytes(raw: &[u8; Self::LEN]) -> Self {
        let u = |at: usize| u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
        Self {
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
        }
    }

    /// Check every size against the others and the real file before allocating anything from them.
    fn is_consistent(&self, file_len: u64, page_bytes: u64, swa_bytes: u64, ring_bytes: u64) -> bool {
        let page = crate::paged_kv::PAGE_SIZE as u64;
        self.n_pages > 0
            && self.n_pages.checked_mul(page) == Some(self.n_tokens)
            && self.n_tokens <= self.geometry[0]
            && self.earliest_valid_pos <= self.n_tokens
            && self.n_pages.checked_mul(page_bytes) == Some(self.global_bytes)
            && self.swa_bytes == swa_bytes
            && if self.dflash_bytes == 0 {
                self.dflash_end == 0
            } else {
                self.dflash_bytes == ring_bytes && (self.n_tokens..=self.geometry[0]).contains(&self.dflash_end)
            }
            && Self::LEN as u64 + self.n_tokens * 4 + self.global_bytes + self.swa_bytes + self.dflash_bytes == file_len
    }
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
    pub layers: Vec<LayerKv>,
    pub n_global: usize,
    pub n_swa: usize,
    pub total_vram_bytes: usize,

    /// Currently resident tokens in GPU KV cache (single-request CLI / legacy path).
    pub active_slot_id: String,
    pub active_tokens: Vec<u32>,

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
            layers,
            n_global,
            n_swa,
            total_vram_bytes,
            active_slot_id: "default".to_string(),
            active_tokens: Vec::new(),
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

    fn snapshot_geometry(&self) -> [u64; 4] {
        [self.max_ctx, self.swa_ring, self.n_global, self.n_swa].map(|v| v as u64)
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

    fn paged_snapshot_magic(&self) -> &'static [u8; 4] {
        if self.swa_q8 { b"GKP8" } else { b"GKP7" }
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
        dflash: Option<&crate::dflash::DFlash2Drafter>,
        stream: &CudaStream,
    ) -> Result<f64> {
        let t0 = Instant::now();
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
                df.restore_rings(&*df_ptr, stream)?;
            }
        }
        stream.sync()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        let slot_mut = self.parked.get_mut(slot_id).unwrap();
        slot_mut.last_used = Instant::now();
        self.active_slot_id = slot_id.to_string();
        self.active_tokens = slot_mut.tokens.clone();
        Ok(ms)
    }

    pub fn safe_prefix_len(&self, cached: &[u32], prompt: &[u32]) -> usize {
        let mut lcp = 0usize;
        let limit = cached.len().min(prompt.len());
        while lcp < limit && cached[lcp] == prompt[lcp] {
            lcp += 1;
        }
        if lcp == prompt.len() && lcp > 0 {
            lcp -= 1;
        }
        // The last step may have written up to 15 rejected drafts past the end of `cached`.
        if (cached.len() + 15).saturating_sub(lcp) > self.swa_ring.saturating_sub(2048) {
            return 0;
        }
        lcp
    }

    /// Persist up to `max_entries` warm Radix+SWA snapshots from `PagedKvPool` to `dir` as `.kvpaged`
    /// files on graceful SIGTERM so warm prefixes survive container restarts in Unified Paged Mode!
    /// Uses versioned magic (`GKP7`/`GKP8`, coalesced plane-major pages), model/config fingerprint,
    /// `earliest_valid_pos`, `abl_on`, checked writes, and atomic rename publication.
    pub fn save_paged_radix_to_dir(
        &self,
        pool: &crate::paged_kv::PagedKvPool,
        dir: &Path,
        max_entries: usize,
        stream: &CudaStream,
    ) -> Result<usize> {
        let fingerprint = self.config_fingerprint.context("snapshots are not enabled for this engine")?;
        std::fs::create_dir_all(dir)?;
        let snaps = pool.export_intact_snapshots(max_entries);
        let magic = self.paged_snapshot_magic();
        let t0 = Instant::now();
        if snaps.is_empty() { return Ok(0); }
        let saved = snaps.len();
        publish_generation(dir, |stage| {
            for (idx, (snap, pages)) in snaps.into_iter().enumerate() {
                let global_buf = self.park_global_pages(&pages, stream)
                    .with_context(|| format!("copying snapshot {idx}"))?;
                let mut f = std::fs::File::create_new(stage.join(format!("radix_{idx:02}.kvpaged")))?;
                let header = SnapshotHeader {
                    magic: *magic,
                    fingerprint,
                    geometry: self.snapshot_geometry(),
                    earliest_valid_pos: snap.earliest_valid_pos as u64,
                    abl_on: snap.abl_on,
                    n_tokens: snap.tokens.len() as u64,
                    n_pages: pages.len() as u64,
                    global_bytes: global_buf.len_bytes() as u64,
                    swa_bytes: snap.swa_pinned.len_bytes() as u64,
                    dflash_bytes: snap.dflash_pinned.as_ref().map_or(0, |b| b.len_bytes()) as u64,
                    dflash_end: snap.dflash_pinned.as_ref().map_or(0, |_| snap.dflash_end) as u64,
                };
                f.write_all(&header.to_bytes())?;
                f.write_all(&snap.tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())?;
                for buf in [Some(&global_buf), Some(&snap.swa_pinned), snap.dflash_pinned.as_ref()].into_iter().flatten() {
                    f.write_all(unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len_bytes()) })?;
                }
                f.sync_all()?;
            }
            Ok(())
        })?;
        if saved > 0 {
            eprintln!(
                "[glimmer-kv] Saved {saved} warm Radix+SWA snapshot(s) to {} in {:.1} ms",
                dir.display(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(saved)
    }

    /// Reload persisted `.kvpaged` Radix+SWA snapshots directly into `PagedKvPool` on startup!
    /// Rejects legacy snapshots without `GKP7`/`GKP8` magic or mismatched `config_fingerprint`.
    pub fn load_paged_radix_from_dir(
        &mut self,
        pool: &mut crate::paged_kv::PagedKvPool,
        dir: &Path,
        stream: &CudaStream,
    ) -> Result<usize> {
        if !dir.is_dir() {
            return Ok(0);
        }
        let fingerprint = self.config_fingerprint.context("snapshots are not enabled for this engine")?;
        let t0 = Instant::now();
        let mut loaded = 0usize;
        if let Err(e) = remove_leftovers(dir) {
            eprintln!("[glimmer-kv] Warning: could not remove old cache files: {e}");
        }
        let active = current_generation(dir)?.unwrap_or_else(|| dir.to_owned());
        for entry in std::fs::read_dir(active)?.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("kvpaged") {
                continue;
            }
            let Ok(mut f) = std::fs::File::open(&path) else { continue };
            let Ok(file_len) = f.metadata().map(|m| m.len()) else { continue };
            let mut raw = [0u8; SnapshotHeader::LEN];
            if f.read_exact(&mut raw).is_err() {
                continue;
            }
            let header = SnapshotHeader::from_bytes(&raw);
            if header.magic != *self.paged_snapshot_magic()
                || header.fingerprint != fingerprint
                || header.geometry != self.snapshot_geometry()
            {
                continue; // written by another model, configuration or version
            }
            let page_bytes = (self.n_global * Self::global_page_layer_bytes()) as u64;
            let swa_bytes = self.swa_slot_total_bytes() as u64;
            if !header.is_consistent(file_len, page_bytes, swa_bytes, self.ring_bytes as u64) {
                eprintln!("[glimmer-kv] Ignoring damaged snapshot {}", path.display());
                continue;
            }
            let n_pages = header.n_pages as usize;
            if !pool.can_alloc_pages(n_pages) {
                continue;
            }
            let mut tok_bytes = vec![0u8; header.n_tokens as usize * 4];
            if f.read_exact(&mut tok_bytes).is_err() { continue; }
            let tokens: Vec<u32> = tok_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let Ok(mut g_buf) = PinnedHostBuf::alloc(header.global_bytes as usize) else { continue };
            let Ok(mut s_buf) = self.acquire_swa_pinned() else { continue };
            if f.read_exact(g_buf.as_mut_slice()).is_err() { continue; }
            if f.read_exact(s_buf.as_mut_slice()).is_err() { continue; }
            let mut ring = None;
            if header.dflash_bytes > 0 {
                let Ok(mut buf) = self.acquire_ring_pinned() else { continue };
                if f.read_exact(buf.as_mut_slice()).is_err() { continue; }
                ring = Some(buf);
            }

            let Ok(pages) = pool.alloc_pages(n_pages) else { continue };
            if self.restore_global_pages(&pages, &g_buf, stream).is_ok() {
                let unused = pool.register_prefix_full(
                    &tokens,
                    &pages,
                    s_buf,
                    None,
                    ring,
                    header.earliest_valid_pos as usize,
                    header.abl_on,
                    &[],
                );
                pool.set_dflash_end(&tokens, header.abl_on, header.dflash_end as usize);
                unused.into_iter().for_each(|b| self.recycle_pinned(b));
                pool.release_pages(&pages); // ref_count=0 so cached & evictable!
                loaded += 1;
            } else {
                pool.release_pages(&pages);
            }
        }
        if loaded > 0 {
            eprintln!(
                "[glimmer-kv] Restored {loaded} warm Radix+SWA snapshot(s) from {} in {:.1} ms",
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

    #[test]
    fn damaged_snapshot_headers_are_rejected_before_allocating() {
        let good = SnapshotHeader {
            magic: *b"GKP5",
            fingerprint: 0x1234,
            geometry: [1 << 20, 2560, 13, 39],
            earliest_valid_pos: 64,
            abl_on: true,
            n_tokens: 192,
            n_pages: 3,
            global_bytes: 3 * 1000,
            swa_bytes: 500,
            dflash_bytes: 0,
            dflash_end: 0,
        };
        let raw = good.to_bytes();
        assert_eq!(SnapshotHeader::from_bytes(&raw), good);
        let file_len = SnapshotHeader::LEN as u64 + 192 * 4 + 3000 + 500;
        assert!(good.is_consistent(file_len, 1000, 500, 77));
        assert!(!good.is_consistent(file_len - 1, 1000, 500, 77), "truncated file");
        // Any changed size field, however large, must be caught without overflowing.
        for at in 44..SnapshotHeader::LEN {
            if at == 52 {
                continue; // `abl_on` is a flag, not a size
            }
            for v in [0xFF, 0xFE] {
                let mut bad = raw;
                bad[at] = v;
                assert!(!SnapshotHeader::from_bytes(&bad).is_consistent(file_len, 1000, 500, 77), "byte {at}");
            }
        }
    }
}

#[test]
fn startup_removes_leftovers_but_nothing_else() {
    let dir = std::env::temp_dir().join(format!("glimmer-leftovers-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let touch = |name: &str| std::fs::write(dir.join(name), "x").unwrap();
    let killed = dir.join(format!("radix-{:032x}", 7));
    std::fs::create_dir(&killed).unwrap();
    std::fs::write(killed.join("radix_00.kvpaged"), "half").unwrap();
    for name in ["radix_00.kvpaged", "notes.txt", "radix_ab.kvpaged"] {
        touch(name);
    }
    // Without a published generation the loose files may be the only cache there is.
    remove_leftovers(&dir).unwrap();
    assert!(killed.exists() && dir.join("radix_00.kvpaged").exists());

    publish_generation(&dir, |stage| Ok(std::fs::write(stage.join("radix_00.kvpaged"), "ok")?)).unwrap();
    remove_leftovers(&dir).unwrap();
    assert!(!killed.exists() && !dir.join("radix_00.kvpaged").exists());
    assert!(dir.join("notes.txt").exists() && dir.join("radix_ab.kvpaged").exists());
    let current = current_generation(&dir).unwrap().unwrap();
    assert_eq!(std::fs::read(current.join("radix_00.kvpaged")).unwrap(), b"ok");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn failed_snapshot_keeps_last_complete_generation() {
    let dir = std::env::temp_dir().join(format!("glimmer-publish-{}-{}",
        std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir(&dir).unwrap();
    let legacy = dir.join("unrelated.kvpaged");
    std::fs::write(&legacy, "legacy").unwrap();
    assert!(current_generation(&dir).unwrap().is_none());
    let save = |dir: &Path| -> Result<()> {
        std::fs::write(dir.join("radix_00.kvpaged"), "saved")?;
        Ok(())
    };
    publish_generation(&dir, save).unwrap();
    let old = current_generation(&dir).unwrap().unwrap();
    assert!(publish_generation(&dir, |stage| {
        save(stage)?;
        Err(std::io::Error::from_raw_os_error(28).into())
    }).is_err());
    assert_eq!(current_generation(&dir).unwrap().unwrap(), old);
    assert_eq!(std::fs::read(old.join("radix_00.kvpaged")).unwrap(), b"saved");
    publish_generation(&dir, save).unwrap();
    assert!(!old.exists());
    assert!(legacy.exists());
    std::fs::remove_dir_all(dir).unwrap();
}
