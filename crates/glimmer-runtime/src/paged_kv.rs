use anyhow::{bail, ensure, Result};
use glimmer_cuda::runtime::PinnedHostBuf;
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::Instant;

pub const PAGE_SIZE: usize = 64;

fn fnv1a_page(seed: u64, tokens: &[u32]) -> u64 {
    let mut h = if seed == 0 { 0xcbf2_9ce4_8422_2325 } else { seed };
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Compute chained 64-token page hashes for all full pages in `tokens`.
pub fn compute_page_hashes(tokens: &[u32]) -> Vec<u64> {
    let n_pages = tokens.len() / PAGE_SIZE;
    let mut hashes = Vec::with_capacity(n_pages);
    let mut h = 0u64;
    for p in 0..n_pages {
        h = fnv1a_page(h, &tokens[p * PAGE_SIZE..(p + 1) * PAGE_SIZE]);
        hashes.push(h);
    }
    hashes
}

/// Two-tier offload buffer for paused jobs (#4 Priority Lane Pause-and-Offload):
/// - Tier 1: Pinned DDR4 RAM (2.1–3.9 ms SWA, 1.5 ms per 10K Global pages)
/// - Tier 2: NVMe spill file (`/slots/paused/<id>.bin`) if DDR4 pause budget is exceeded!
enum OffloadedInner {
    Pinned(PinnedHostBuf),
    Nvme { path: PathBuf, len: usize },
}

pub struct OffloadedBuf(Option<OffloadedInner>);

impl OffloadedBuf {
    #[allow(non_snake_case)]
    pub fn Pinned(buf: PinnedHostBuf) -> Self {
        Self(Some(OffloadedInner::Pinned(buf)))
    }

    pub fn len_bytes(&self) -> usize {
        match &self.0 {
            Some(OffloadedInner::Pinned(b)) => b.len_bytes(),
            Some(OffloadedInner::Nvme { len, .. }) => *len,
            None => 0,
        }
    }

    pub fn is_pinned(&self) -> bool {
        matches!(self.0, Some(OffloadedInner::Pinned(_)))
    }

    /// Spill a DDR4 pinned buffer out to NVMe file `path`, freeing pinned RAM immediately.
    pub fn spill_to_nvme(&mut self, path: PathBuf) -> Result<()> {
        if let Some(OffloadedInner::Pinned(buf)) = &self.0 {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let len = buf.len_bytes();
            let mut f = std::fs::File::create(&path)?;
            let slice = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, len) };
            f.write_all(slice)?;
            self.0 = Some(OffloadedInner::Nvme { path, len });
        }
        Ok(())
    }

    /// Materialize back into a pinned DDR4 buffer (deleting the temporary NVMe file if spilled).
    pub fn into_pinned(mut self) -> Result<PinnedHostBuf> {
        match self.0.take() {
            Some(OffloadedInner::Pinned(b)) => Ok(b),
            Some(OffloadedInner::Nvme { path, len }) => {
                let mut buf = PinnedHostBuf::alloc(len)?;
                let mut f = std::fs::File::open(&path)?;
                f.read_exact(buf.as_mut_slice())?;
                let _ = std::fs::remove_file(&path);
                Ok(buf)
            }
            None => bail!("OffloadedBuf already consumed"),
        }
    }
}

impl Drop for OffloadedBuf {
    fn drop(&mut self) {
        if let Some(OffloadedInner::Nvme { path, .. }) = self.0.take() {
            if !path.as_os_str().is_empty() {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}

struct PageMeta {
    ref_count: u32,
    prefix_hash: Option<u64>,
    last_used: Instant,
}

struct RadixEntry {
    phys_page: i32,
    tokens: [u32; PAGE_SIZE],
}

pub struct SwaPrefixSnapshot {
    pub prefix_hash: u64,
    pub prefix_len: usize,
    pub tokens: Vec<u32>,
    pub page_hashes: Vec<u64>,
    pub swa_pinned: PinnedHostBuf,
    /// Optional 13.1 MiB pinned DFlash 2 drafter tap ring for instant full-speed Turn 2+ DFlash!
    pub dflash_pinned: Option<PinnedHostBuf>,
    /// Optional live GPU SWA slot holding this exact clean prefix for 0.11 ms D2D forking (#3)!
    pub live_gpu_slot: Option<usize>,
    pub last_used: Instant,
}

/// Unified Paged Global KV Pool (64-token blocks over the 1M-token Planar-uint4 GPU pool -> 0 GiB extra VRAM!)
/// + Block-Granular Radix Prefix Cache + Pinned DDR4 SWA Prefix Snapshots + Direct GPU-to-GPU D2D SWA Forking!
pub struct PagedKvPool {
    pub total_pages: usize,
    pub max_swa_slots: usize,
    pages: Vec<PageMeta>,
    free_pages: Vec<i32>,
    radix: HashMap<u64, RadixEntry>,
    free_swa_slots: VecDeque<usize>,
    swa_snapshots: HashMap<(u64, usize), SwaPrefixSnapshot>,
    max_swa_snapshots: usize,
}

impl PagedKvPool {
    pub fn new(max_ctx: usize, max_swa_slots: usize) -> Self {
        let total_pages = max_ctx / PAGE_SIZE;
        let now = Instant::now();
        let pages = (0..total_pages)
            .map(|_| PageMeta {
                ref_count: 0,
                prefix_hash: None,
                last_used: now,
            })
            .collect();
        let free_pages = (0..total_pages as i32).rev().collect();
        let free_swa_slots = (0..max_swa_slots).collect();
        Self {
            total_pages,
            max_swa_slots,
            pages,
            free_pages,
            radix: HashMap::new(),
            free_swa_slots,
            swa_snapshots: HashMap::new(),
            max_swa_snapshots: 32, // up to ~3.1 GiB F16 or ~1.6 GiB Q8 in 128 GiB DDR4 RAM
        }
    }

    pub fn reset(&mut self) {
        let now = Instant::now();
        for p in &mut self.pages {
            p.ref_count = 0;
            p.prefix_hash = None;
            p.last_used = now;
        }
        self.free_pages.clear();
        for id in (0..self.total_pages as i32).rev() {
            self.free_pages.push(id);
        }
        self.radix.clear();
        self.swa_snapshots.clear();
        self.free_swa_slots.clear();
        for s in 0..self.max_swa_slots {
            self.free_swa_slots.push_back(s);
        }
    }

    pub fn alloc_swa_slot(&mut self) -> Option<usize> {
        self.free_swa_slots.pop_front()
    }

    pub fn free_swa_slot(&mut self, slot: usize) {
        if !self.free_swa_slots.contains(&slot) {
            self.free_swa_slots.push_back(slot);
        }
    }

    pub fn free_swa_slot_count(&self) -> usize {
        self.free_swa_slots.len()
    }

    pub fn pinned_page_count(&self) -> usize {
        self.pages.iter().filter(|p| p.ref_count > 0).count()
    }

    /// Number of pages currently available immediately OR evictable from unpinned Radix entries.
    pub fn unpinned_page_count(&self) -> usize {
        self.total_pages.saturating_sub(self.pinned_page_count())
    }

    pub fn can_alloc_pages(&self, needed: usize) -> bool {
        self.unpinned_page_count() >= needed
    }

    pub fn cached_radix_pages(&self) -> usize {
        self.radix.len()
    }

    /// Clear `live_gpu_slot` on any snapshot referencing `slot` (MUST be called before writing new tokens to `slot`!).
    pub fn invalidate_live_gpu_slot(&mut self, slot: usize) {
        for snap in self.swa_snapshots.values_mut() {
            if snap.live_gpu_slot == Some(slot) {
                snap.live_gpu_slot = None;
            }
        }
    }

    /// Mark `slot` as holding the exact clean SWA state of snapshot `key` (enabling 0.11 ms D2D forking!).
    pub fn set_live_gpu_slot(&mut self, key: &(u64, usize), slot: usize) {
        self.invalidate_live_gpu_slot(slot);
        if let Some(snap) = self.swa_snapshots.get_mut(key) {
            snap.live_gpu_slot = Some(slot);
        }
    }

    /// Allocate one physical 64-token page (evicting the LRU unpinned Radix page if `free_pages` is empty).
    pub fn alloc_page(&mut self) -> Result<i32> {
        if let Some(pid) = self.free_pages.pop() {
            let meta = &mut self.pages[pid as usize];
            meta.ref_count = 1;
            meta.prefix_hash = None;
            meta.last_used = Instant::now();
            return Ok(pid);
        }
        let victim = self
            .pages
            .iter()
            .enumerate()
            .filter(|(_, m)| m.ref_count == 0)
            .min_by_key(|(_, m)| m.last_used)
            .map(|(i, _)| i);
        let Some(vid) = victim else {
            bail!(
                "PagedKvPool exhausted all {} pages ({} tokens pinned by active batch!)",
                self.total_pages,
                self.total_pages * PAGE_SIZE
            );
        };
        if let Some(old_h) = self.pages[vid].prefix_hash.take() {
            self.radix.remove(&old_h);
        }
        self.pages[vid].ref_count = 1;
        self.pages[vid].last_used = Instant::now();
        Ok(vid as i32)
    }

    /// Decrement refcount on all pages owned by a finished or offloaded sequence.
    pub fn release_pages(&mut self, block_table: &[i32]) {
        for &pid in block_table {
            let meta = &mut self.pages[pid as usize];
            if meta.ref_count > 0 {
                meta.ref_count -= 1;
                meta.last_used = Instant::now();
                if meta.ref_count == 0 && meta.prefix_hash.is_none() {
                    self.free_pages.push(pid);
                }
            }
        }
    }

    pub fn register_prefix_with_swa(
        &mut self,
        tokens: &[u32],
        block_table: &[i32],
        swa_pinned: PinnedHostBuf,
    ) {
        self.register_prefix_with_swa_and_slot(tokens, block_table, swa_pinned, None);
    }

    /// Register full 64-token pages `0..n_full` into the Radix prefix tree + store matching SWA snapshot
    /// and optional `live_gpu_slot` for 0.11 ms GPU-to-GPU D2D forking (#3)!
    pub fn register_prefix_with_swa_and_slot(
        &mut self,
        tokens: &[u32],
        block_table: &[i32],
        swa_pinned: PinnedHostBuf,
        live_gpu_slot: Option<usize>,
    ) {
        self.register_prefix_full(tokens, block_table, swa_pinned, live_gpu_slot, None);
    }

    /// Full registration with optional `live_gpu_slot` + optional `dflash_pinned` (13.1 MiB) for Turn 2+ DFlash 2!
    pub fn register_prefix_full(
        &mut self,
        tokens: &[u32],
        block_table: &[i32],
        swa_pinned: PinnedHostBuf,
        live_gpu_slot: Option<usize>,
        dflash_pinned: Option<PinnedHostBuf>,
    ) {
        let n_full = (tokens.len() / PAGE_SIZE).min(block_table.len());
        if n_full == 0 {
            return;
        }
        let prefix_len = n_full * PAGE_SIZE;
        let hashes = compute_page_hashes(&tokens[..prefix_len]);
        let now = Instant::now();
        for p in 0..n_full {
            let h = hashes[p];
            let pid = block_table[p];
            let mut arr = [0u32; PAGE_SIZE];
            arr.copy_from_slice(&tokens[p * PAGE_SIZE..(p + 1) * PAGE_SIZE]);

            if !self.radix.contains_key(&h) {
                let meta = &mut self.pages[pid as usize];
                if meta.prefix_hash.is_none() {
                    meta.prefix_hash = Some(h);
                    meta.last_used = now;
                    self.radix.insert(h, RadixEntry { phys_page: pid, tokens: arr });
                }
            }
        }
        let end_hash = *hashes.last().unwrap();

        if let Some(slot) = live_gpu_slot {
            self.invalidate_live_gpu_slot(slot);
        }

        if self.swa_snapshots.len() >= self.max_swa_snapshots
            && !self.swa_snapshots.contains_key(&(end_hash, prefix_len))
        {
            if let Some(oldest_k) = self
                .swa_snapshots
                .iter()
                .min_by_key(|(_, s)| s.last_used)
                .map(|(k, _)| *k)
            {
                self.swa_snapshots.remove(&oldest_k);
            }
        }
        self.swa_snapshots.insert(
            (end_hash, prefix_len),
            SwaPrefixSnapshot {
                prefix_hash: end_hash,
                prefix_len,
                tokens: tokens[..prefix_len].to_vec(),
                page_hashes: hashes,
                swa_pinned,
                dflash_pinned,
                live_gpu_slot,
                last_used: now,
            },
        );
    }

    /// Find the longest cached prefix of `prompt_tokens` (leaving at least 1 token to run forward!)
    /// that has BOTH all Global Radix pages intact AND an exact or non-overwritten SWA ring snapshot!
    /// Pins matched Global pages (`ref_count += 1`) and returns `(matched_len, pinned_pages, swa_key, live_gpu_slot)`.
    pub fn match_and_pin_prefix(
        &mut self,
        prompt_tokens: &[u32],
        swa_ring: usize,
        swa_window: usize,
    ) -> Option<(usize, Vec<i32>, (u64, usize), Option<usize>)> {
        let usable = prompt_tokens.len().saturating_sub(1);
        let max_pages = usable / PAGE_SIZE;
        if max_pages == 0 || self.swa_snapshots.is_empty() {
            return None;
        }
        let hashes = compute_page_hashes(&prompt_tokens[..max_pages * PAGE_SIZE]);

        for n_p in (1..=max_pages).rev() {
            let end_h = hashes[n_p - 1];
            let p_len = n_p * PAGE_SIZE;
            // Exact snapshot match OR any longer snapshot whose SWA ring (`swa_ring`) has NOT
            // overwritten any position in `[p_len - swa_window .. p_len)` (with +PAGE_SIZE margin
            // for up to 63 trailing decoded tokens written before snapshot capture!).
            let swa_key = if self.swa_snapshots.contains_key(&(end_h, p_len)) {
                (end_h, p_len)
            } else {
                let needed_floor = p_len.saturating_sub(swa_window);
                let Some(sub_key) = self
                    .swa_snapshots
                    .iter()
                    .filter(|(_, s)| {
                        s.page_hashes.len() >= n_p
                            && s.page_hashes[n_p - 1] == end_h
                            && (s.prefix_len + PAGE_SIZE).saturating_sub(swa_ring) <= needed_floor
                    })
                    .max_by_key(|(_, s)| (s.live_gpu_slot.is_some(), s.last_used))
                    .map(|(k, _)| *k)
                else {
                    continue;
                };
                sub_key
            };

            let mut matched_pages = Vec::with_capacity(n_p);
            let mut all_ok = true;
            for p in 0..n_p {
                let h = hashes[p];
                let slice = &prompt_tokens[p * PAGE_SIZE..(p + 1) * PAGE_SIZE];
                match self.radix.get(&h) {
                    Some(entry) if entry.tokens == slice => {
                        matched_pages.push(entry.phys_page);
                    }
                    _ => {
                        all_ok = false;
                        break;
                    }
                }
            }
            if all_ok {
                let now = Instant::now();
                for &pid in &matched_pages {
                    let meta = &mut self.pages[pid as usize];
                    meta.ref_count += 1;
                    meta.last_used = now;
                }
                let live_slot = if let Some(snap) = self.swa_snapshots.get_mut(&swa_key) {
                    snap.last_used = now;
                    snap.live_gpu_slot
                } else {
                    None
                };
                return Some((p_len, matched_pages, swa_key, live_slot));
            }
        }
        None
    }

    pub fn get_swa_snapshot(&self, key: &(u64, usize)) -> Option<&PinnedHostBuf> {
        self.swa_snapshots.get(key).map(|s| &s.swa_pinned)
    }

    pub fn get_dflash_snapshot(&self, key: &(u64, usize)) -> Option<&PinnedHostBuf> {
        self.swa_snapshots.get(key).and_then(|s| s.dflash_pinned.as_ref())
    }

    /// Ensure `block_table` has enough allocated physical pages to cover `total_tokens` positions.
    pub fn ensure_pages(&mut self, block_table: &mut Vec<i32>, total_tokens: usize) -> Result<()> {
        let needed = (total_tokens + PAGE_SIZE - 1) / PAGE_SIZE;
        ensure!(needed <= self.total_pages, "sequence length {total_tokens} exceeds max_ctx");
        while block_table.len() < needed {
            let pid = self.alloc_page()?;
            block_table.push(pid);
        }
        Ok(())
    }

    /// Export up to `max_entries` most-recently-used intact Radix+SWA snapshots for graceful SIGTERM persistence!
    pub fn export_intact_snapshots(&self, max_entries: usize) -> Vec<(Vec<u32>, Vec<i32>, &PinnedHostBuf)> {
        let mut snaps: Vec<&SwaPrefixSnapshot> = self.swa_snapshots.values().collect();
        snaps.sort_by(|a, b| b.last_used.cmp(&a.last_used));
        let mut out = Vec::new();
        for s in snaps {
            if out.len() >= max_entries {
                break;
            }
            let mut pages = Vec::with_capacity(s.page_hashes.len());
            let mut all_ok = true;
            for &h in &s.page_hashes {
                if let Some(e) = self.radix.get(&h) {
                    pages.push(e.phys_page);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok && !pages.is_empty() {
                out.push((s.tokens.clone(), pages, &s.swa_pinned));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_page_hashes_chains_deterministically() {
        let a: Vec<u32> = (0..256).collect();
        let mut b = a.clone();
        b[130] = 9999;
        let ha = compute_page_hashes(&a);
        let hb = compute_page_hashes(&b);
        assert_eq!(ha.len(), 4);
        assert_eq!(ha[0], hb[0]);
        assert_eq!(ha[1], hb[1]);
        assert_ne!(ha[2], hb[2]);
        assert_ne!(ha[3], hb[3]);
    }
}
