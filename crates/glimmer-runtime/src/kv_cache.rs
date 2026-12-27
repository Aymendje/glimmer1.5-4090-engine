use anyhow::{ensure, Context, Result};
use glimmer_cuda::runtime::{
    rt_kv_park_global_layer, rt_kv_park_pages_layer, rt_kv_restore_global_layer,
    rt_kv_restore_pages_layer, CudaStream, GpuBuf, PinnedHostBuf,
};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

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

pub struct HybridKvCache {
    pub max_ctx: usize,
    pub swa_ring: usize,
    pub max_batch: usize,
    pub swa_q8: bool,
    /// Fingerprint of model weights, tokenizer, prefill mode, and ABL configuration so
    /// incompatible disk snapshots are automatically ignored on startup.
    pub config_fingerprint: u64,
    pub layers: Vec<LayerKv>,
    pub n_global: usize,
    pub n_swa: usize,
    pub total_vram_bytes: usize,

    /// Currently resident tokens in GPU KV cache (single-request CLI / legacy path).
    pub active_slot_id: String,
    pub active_tokens: Vec<u32>,

    /// Multi-slot DDR4 parked sessions (keyed by slot_id) so Home Assistant never wipes 1M research!
    pub parked: HashMap<String, ParkedSlot>,
    pub max_parked_bytes: usize,
    /// Optional idle expiration TTL for parked DDR4 slots (None = never expire).
    pub slot_idle_ttl: Option<Duration>,
    /// Pre-allocated reusable pinned DDR4 SWA buffers (eliminates ~55 ms cudaHostAlloc on pause/resume!).
    swa_pinned_pool: Vec<PinnedHostBuf>,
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
            config_fingerprint: 0,
            layers,
            n_global,
            n_swa,
            total_vram_bytes,
            active_slot_id: "default".to_string(),
            active_tokens: Vec::new(),
            parked: HashMap::new(),
            max_parked_bytes: 64 * 1024 * 1024 * 1024, // up to 64 GiB of the 128 GiB DDR4!
            slot_idle_ttl: Some(Duration::from_secs(7200)), // 2 hours default idle TTL
            swa_pinned_pool,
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
            Ok(buf)
        } else {
            PinnedHostBuf::alloc(self.swa_slot_total_bytes())
        }
    }

    /// Return a pinned DDR4 SWA buffer to the reusable pool instead of calling `cudaFreeHost`.
    pub fn recycle_swa_pinned(&mut self, buf: PinnedHostBuf) {
        if buf.len_bytes() == self.swa_slot_total_bytes() && self.swa_pinned_pool.len() < 16 {
            self.swa_pinned_pool.push(buf);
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

    fn snapshot_magic(&self) -> &'static [u8; 4] {
        if self.swa_q8 { b"GKV4" } else { b"GKV3" }
    }

    fn paged_snapshot_magic(&self) -> &'static [u8; 4] {
        if self.swa_q8 { b"GKP6" } else { b"GKP5" }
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
        if cached.len().saturating_sub(lcp) > self.swa_ring.saturating_sub(2048) {
            return 0;
        }
        lcp
    }

    /// Persist active + parked DDR4 KV slots to `dir` on graceful SIGTERM.
    pub fn save_all_slots_to_dir(
        &mut self,
        dir: &Path,
        dflash: Option<&crate::dflash::DFlash2Drafter>,
        stream: &CudaStream,
    ) -> Result<usize> {
        self.evict_expired();
        if !self.active_tokens.is_empty() {
            let active_id = self.active_slot_id.clone();
            let _ = self.park_active(&active_id, dflash, stream);
        }
        std::fs::create_dir_all(dir)?;
        let mut saved = 0usize;
        let t0 = Instant::now();
        let magic = self.snapshot_magic();
        let mut written_files = std::collections::HashSet::new();
        for (slot_id, slot) in &self.parked {
            let safe_name: String = slot_id
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
                .collect();
            let final_name = format!("{safe_name}.kvslot");
            let final_path = dir.join(&final_name);
            let tmp_path = dir.join(format!("{safe_name}.kvslot.tmp"));
            let write_res: Result<()> = (|| {
                let mut f = std::fs::File::create(&tmp_path)?;
                let g_bytes = slot.global_pinned.len_bytes() as u64;
                let s_bytes = slot.swa_pinned.len_bytes() as u64;
                let d_bytes = slot.dflash_pinned.as_ref().map(|b| b.len_bytes() as u64).unwrap_or(0);
                f.write_all(magic)?;
                f.write_all(&self.config_fingerprint.to_le_bytes())?;
                f.write_all(&(self.max_ctx as u64).to_le_bytes())?;
                f.write_all(&(self.swa_ring as u64).to_le_bytes())?;
                f.write_all(&(self.n_global as u64).to_le_bytes())?;
                f.write_all(&(self.n_swa as u64).to_le_bytes())?;
                f.write_all(&(slot.seq_len as u64).to_le_bytes())?;
                f.write_all(&g_bytes.to_le_bytes())?;
                f.write_all(&s_bytes.to_le_bytes())?;
                f.write_all(&d_bytes.to_le_bytes())?;
                let id_bytes = slot_id.as_bytes();
                f.write_all(&(id_bytes.len() as u32).to_le_bytes())?;
                f.write_all(id_bytes)?;
                for &tok in &slot.tokens {
                    f.write_all(&tok.to_le_bytes())?;
                }
                unsafe {
                    let gs = std::slice::from_raw_parts(slot.global_pinned.as_ptr() as *const u8, g_bytes as usize);
                    f.write_all(gs)?;
                    let ss = std::slice::from_raw_parts(slot.swa_pinned.as_ptr() as *const u8, s_bytes as usize);
                    f.write_all(ss)?;
                    if let Some(ref df) = slot.dflash_pinned {
                        let ds = std::slice::from_raw_parts(df.as_ptr() as *const u8, d_bytes as usize);
                        f.write_all(ds)?;
                    }
                }
                f.sync_all()?;
                std::fs::rename(&tmp_path, &final_path)?;
                Ok(())
            })();
            match write_res {
                Ok(()) => {
                    written_files.insert(final_name);
                    saved += 1;
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&tmp_path);
                    eprintln!("[glimmer-kv] Warning: failed to persist slot '{slot_id}': {e}");
                }
            }
        }
        // Retire stale `.kvslot` and stray `.kvslot.tmp` files only after new snapshots are published.
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if (name.ends_with(".kvslot") && !written_files.contains(&name))
                    || name.ends_with(".kvslot.tmp")
                {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
        eprintln!(
            "[glimmer-kv] Saved {saved} KV slot snapshot(s) to {} in {:.1} ms",
            dir.display(),
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(saved)
    }

    /// Restore previously persisted `.kvslot` snapshots into pinned DDR4 RAM on startup.
    pub fn load_slots_from_dir(&mut self, dir: &Path) -> Result<usize> {
        if !dir.is_dir() {
            return Ok(0);
        }
        let t0 = Instant::now();
        let mut loaded = 0usize;
        let expected_magic = self.snapshot_magic();
        let read_u64 = |f: &mut std::fs::File| -> Result<u64> {
            let mut b = [0u8; 8];
            f.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        for entry in std::fs::read_dir(dir)?.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("kvslot") {
                continue;
            }
            let Ok(mut f) = std::fs::File::open(&path) else { continue };
            let mut magic = [0u8; 4];
            if f.read_exact(&mut magic).is_err() || &magic != expected_magic {
                continue;
            }
            let Ok(f_fp) = read_u64(&mut f) else { continue };
            if f_fp != self.config_fingerprint {
                continue;
            }
            let Ok(f_max_ctx) = read_u64(&mut f) else { continue };
            let Ok(f_swa_ring) = read_u64(&mut f) else { continue };
            let Ok(f_ng) = read_u64(&mut f) else { continue };
            let Ok(f_ns) = read_u64(&mut f) else { continue };
            if f_max_ctx as usize != self.max_ctx
                || f_swa_ring as usize != self.swa_ring
                || f_ng as usize != self.n_global
                || f_ns as usize != self.n_swa
            {
                continue;
            }
            let Ok(seq_len) = read_u64(&mut f) else { continue };
            let Ok(g_bytes) = read_u64(&mut f) else { continue };
            let Ok(s_bytes) = read_u64(&mut f) else { continue };
            let Ok(d_bytes) = read_u64(&mut f) else { continue };
            if s_bytes as usize != self.swa_slot_total_bytes() {
                continue;
            }
            if self.total_parked_bytes() + (g_bytes + s_bytes + d_bytes) as usize > self.max_parked_bytes {
                break;
            }
            let mut id_len_b = [0u8; 4];
            if f.read_exact(&mut id_len_b).is_err() { continue; }
            let id_len = u32::from_le_bytes(id_len_b) as usize;
            let mut id_buf = vec![0u8; id_len];
            if f.read_exact(&mut id_buf).is_err() { continue; }
            let slot_id = String::from_utf8_lossy(&id_buf).into_owned();

            let mut tok_bytes = vec![0u8; seq_len as usize * 4];
            if f.read_exact(&mut tok_bytes).is_err() { continue; }
            let tokens: Vec<u32> = tok_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();

            let Ok(mut global_pinned) = PinnedHostBuf::alloc(g_bytes as usize) else { continue };
            let Ok(mut swa_pinned) = PinnedHostBuf::alloc(s_bytes as usize) else { continue };
            if f.read_exact(global_pinned.as_mut_slice()).is_err() { continue; }
            if f.read_exact(swa_pinned.as_mut_slice()).is_err() { continue; }
            let dflash_pinned = if d_bytes > 0 {
                let Ok(mut db) = PinnedHostBuf::alloc(d_bytes as usize) else { continue };
                if f.read_exact(db.as_mut_slice()).is_err() { continue; }
                Some(db)
            } else {
                None
            };

            self.parked.insert(
                slot_id,
                ParkedSlot {
                    tokens,
                    seq_len: seq_len as usize,
                    global_pinned,
                    swa_pinned,
                    dflash_pinned,
                    last_used: Instant::now(),
                },
            );
            loaded += 1;
        }
        if loaded > 0 {
            eprintln!(
                "[glimmer-kv] Restored {loaded} persisted KV slot(s) from {} in {:.1} ms",
                dir.display(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(loaded)
    }

    /// Persist up to `max_entries` warm Radix+SWA snapshots from `PagedKvPool` to `dir` as `.kvpaged`
    /// files on graceful SIGTERM so warm prefixes survive container restarts in Unified Paged Mode!
    /// Uses versioned magic (`GKP5`/`GKP6`, coalesced plane-major pages), model/config fingerprint,
    /// `earliest_valid_pos`, `abl_on`, checked writes, and atomic rename publication.
    pub fn save_paged_radix_to_dir(
        &self,
        pool: &crate::paged_kv::PagedKvPool,
        dir: &Path,
        max_entries: usize,
        stream: &CudaStream,
    ) -> Result<usize> {
        std::fs::create_dir_all(dir)?;
        let snaps = pool.export_intact_snapshots(max_entries);
        let magic = self.paged_snapshot_magic();
        let t0 = Instant::now();
        let mut saved = 0usize;
        let mut written_files = std::collections::HashSet::new();
        for (idx, (tokens, pages, swa_buf, earliest_valid_pos, abl_on)) in snaps.into_iter().enumerate() {
            let Ok(global_buf) = self.park_global_pages(&pages, stream) else { continue };
            let final_name = format!("radix_{idx:02}.kvpaged");
            let final_path = dir.join(&final_name);
            let tmp_path = dir.join(format!("radix_{idx:02}.kvpaged.tmp"));
            let write_res: Result<()> = (|| {
                let mut f = std::fs::File::create(&tmp_path)?;
                let g_bytes = global_buf.len_bytes() as u64;
                let s_bytes = swa_buf.len_bytes() as u64;
                f.write_all(magic)?;
                f.write_all(&self.config_fingerprint.to_le_bytes())?;
                f.write_all(&(self.max_ctx as u64).to_le_bytes())?;
                f.write_all(&(self.swa_ring as u64).to_le_bytes())?;
                f.write_all(&(self.n_global as u64).to_le_bytes())?;
                f.write_all(&(self.n_swa as u64).to_le_bytes())?;
                f.write_all(&(earliest_valid_pos as u64).to_le_bytes())?;
                f.write_all(&[u8::from(abl_on)])?;
                f.write_all(&(tokens.len() as u64).to_le_bytes())?;
                f.write_all(&(pages.len() as u64).to_le_bytes())?;
                f.write_all(&g_bytes.to_le_bytes())?;
                f.write_all(&s_bytes.to_le_bytes())?;
                for &tok in &tokens {
                    f.write_all(&tok.to_le_bytes())?;
                }
                unsafe {
                    let gs = std::slice::from_raw_parts(global_buf.as_ptr() as *const u8, g_bytes as usize);
                    f.write_all(gs)?;
                    let ss = std::slice::from_raw_parts(swa_buf.as_ptr() as *const u8, s_bytes as usize);
                    f.write_all(ss)?;
                }
                f.sync_all()?;
                std::fs::rename(&tmp_path, &final_path)?;
                Ok(())
            })();
            match write_res {
                Ok(()) => {
                    written_files.insert(final_name);
                    saved += 1;
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&tmp_path);
                    eprintln!("[glimmer-kv] Warning: failed to persist paged snapshot #{idx}: {e}");
                }
            }
        }
        // Retire stale generation files only after new snapshots are published cleanly.
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if (name.ends_with(".kvpaged") && !written_files.contains(&name))
                    || name.ends_with(".kvpaged.tmp")
                {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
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
    /// Rejects legacy snapshots without `GKP5`/`GKP6` magic or mismatched `config_fingerprint`.
    pub fn load_paged_radix_from_dir(
        &self,
        pool: &mut crate::paged_kv::PagedKvPool,
        dir: &Path,
        stream: &CudaStream,
    ) -> Result<usize> {
        if !dir.is_dir() {
            return Ok(0);
        }
        let expected_magic = self.paged_snapshot_magic();
        let t0 = Instant::now();
        let mut loaded = 0usize;
        let read_u64 = |f: &mut std::fs::File| -> Result<u64> {
            let mut b = [0u8; 8];
            f.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        for entry in std::fs::read_dir(dir)?.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("kvpaged") {
                continue;
            }
            let Ok(mut f) = std::fs::File::open(&path) else { continue };
            let mut magic = [0u8; 4];
            if f.read_exact(&mut magic).is_err() || &magic != expected_magic {
                continue;
            }
            let Ok(f_fp) = read_u64(&mut f) else { continue };
            if f_fp != self.config_fingerprint {
                continue;
            }
            let Ok(f_max_ctx) = read_u64(&mut f) else { continue };
            let Ok(f_swa_ring) = read_u64(&mut f) else { continue };
            let Ok(f_ng) = read_u64(&mut f) else { continue };
            let Ok(f_ns) = read_u64(&mut f) else { continue };
            if f_max_ctx as usize != self.max_ctx
                || f_swa_ring as usize != self.swa_ring
                || f_ng as usize != self.n_global
                || f_ns as usize != self.n_swa
            {
                continue;
            }
            let Ok(f_earliest_valid) = read_u64(&mut f) else { continue };
            let mut abl_b = [0u8; 1];
            if f.read_exact(&mut abl_b).is_err() { continue; }
            let f_abl_on = abl_b[0] != 0;
            let Ok(tok_len) = read_u64(&mut f) else { continue };
            let Ok(n_pages) = read_u64(&mut f) else { continue };
            let Ok(g_bytes) = read_u64(&mut f) else { continue };
            let Ok(s_bytes) = read_u64(&mut f) else { continue };
            if s_bytes as usize != self.swa_slot_total_bytes() || !pool.can_alloc_pages(n_pages as usize) {
                continue;
            }
            let mut tok_bytes = vec![0u8; tok_len as usize * 4];
            if f.read_exact(&mut tok_bytes).is_err() { continue; }
            let tokens: Vec<u32> = tok_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let Ok(mut g_buf) = PinnedHostBuf::alloc(g_bytes as usize) else { continue };
            let Ok(mut s_buf) = PinnedHostBuf::alloc(s_bytes as usize) else { continue };
            if f.read_exact(g_buf.as_mut_slice()).is_err() { continue; }
            if f.read_exact(s_buf.as_mut_slice()).is_err() { continue; }

            let mut pages = Vec::with_capacity(n_pages as usize);
            let mut ok = true;
            for _ in 0..n_pages {
                match pool.alloc_page() {
                    Ok(pid) => pages.push(pid),
                    Err(_) => { ok = false; break; }
                }
            }
            if !ok {
                pool.release_pages(&pages);
                continue;
            }
            if self.restore_global_pages(&pages, &g_buf, stream).is_ok() {
                let _ = pool.register_prefix_full(
                    &tokens,
                    &pages,
                    s_buf,
                    None,
                    None,
                    f_earliest_valid as usize,
                    f_abl_on,
                    &[],
                );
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
