use anyhow::{bail, ensure, Result};
use glimmer_core::digest::hash_large;
use glimmer_cuda::runtime::PinnedHostBuf;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const PAGE_SIZE: usize = 64;

/// Positions the sliding-window layers attend to.
const SWA_WINDOW: usize = 2048;
/// How many fast-lane prefixes are kept out of normal eviction, and how long each may be.
const MAX_PROTECTED: usize = 4;
const MAX_PROTECTED_PAGES: usize = 512;
/// Saved entries that may belong to one conversation.
const MAX_SAVED_PER_CHAT: usize = 3;

fn fnv1a_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    if h == 0 {
        h = 0xcbf2_9ce4_8422_2325;
    }
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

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

/// Ordered per-chunk media identity placed into a prompt sequence.
/// Ensures two different frames, temporal pairs (`A->B` vs `C->B`), resolutions, or token budgets
/// can NEVER alias in the Radix prefix cache even if 31-bit synthetic token IDs collide!
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MediaSpanIdentity {
    /// Start token index in the expanded prompt token sequence.
    pub start_pos: usize,
    /// Number of synthetic vision tokens in this chunk.
    pub n_tokens: usize,
    /// Full 128-bit content + preprocessing + prev-frame + geometry + encoder-revision fingerprint.
    pub identity: u128,
}

fn page_media_spans(page_idx: usize, media_spans: &[MediaSpanIdentity]) -> Vec<MediaSpanIdentity> {
    let p_start = page_idx * PAGE_SIZE;
    let p_end = p_start + PAGE_SIZE;
    media_spans
        .iter()
        .copied()
        .filter(|m| m.start_pos < p_end && m.start_pos + m.n_tokens > p_start)
        .collect()
}

/// Compute chained 64-token page hashes for all full pages in `tokens` (text-only, `abl_on=false`).
pub fn compute_page_hashes(tokens: &[u32]) -> Vec<u64> {
    compute_page_hashes_ex(tokens, &[], false)
}

/// Compute chained 64-token page hashes incorporating `abl_on` execution mode and full 128-bit
/// `MediaSpanIdentity` metadata for every overlapping media chunk on each page.
pub fn compute_page_hashes_ex(
    tokens: &[u32],
    media_spans: &[MediaSpanIdentity],
    abl_on: bool,
) -> Vec<u64> {
    let n_pages = tokens.len() / PAGE_SIZE;
    let mut hashes = Vec::with_capacity(n_pages);
    let mut h = if abl_on {
        fnv1a_bytes(0, b"abl:on")
    } else {
        0u64
    };
    for p in 0..n_pages {
        h = fnv1a_page(h, &tokens[p * PAGE_SIZE..(p + 1) * PAGE_SIZE]);
        if !media_spans.is_empty() {
            let p_start = p * PAGE_SIZE;
            let p_end = p_start + PAGE_SIZE;
            for m in media_spans {
                if m.start_pos < p_end && m.start_pos + m.n_tokens > p_start {
                    h = fnv1a_bytes(h, &(m.start_pos as u64).to_le_bytes());
                    h = fnv1a_bytes(h, &(m.n_tokens as u64).to_le_bytes());
                    h = fnv1a_bytes(h, &m.identity.to_le_bytes());
                }
            }
        }
        hashes.push(h);
    }
    hashes
}

/// Two-tier offload buffer for paused jobs (#4 Priority Lane Pause-and-Offload):
/// - Tier 1: Pinned DDR4 RAM (2.1–3.9 ms SWA, 1.5 ms per 10K Global pages)
/// - Tier 2: NVMe spill file (`/slots/paused/<id>.bin`) if DDR4 pause budget is exceeded!
enum OffloadedInner {
    Pinned(PinnedHostBuf),
    /// With the hash of its content: a damaged file must not change the rest of a reply.
    Nvme { path: PathBuf, len: usize, hash: u64 },
}

#[derive(Default)]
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
            let slice = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, len) };
            if let Err(e) = std::fs::File::create(&path).and_then(|mut f| f.write_all(slice)) {
                // Half a file is of no use, and the disk may be full.
                let _ = std::fs::remove_file(&path);
                return Err(e.into());
            }
            self.0 = Some(OffloadedInner::Nvme { path, len, hash: hash_large(slice) });
        }
        Ok(())
    }

    /// Materialize back into a pinned DDR4 buffer (always deleting the temporary NVMe file, even on error).
    pub fn into_pinned(mut self) -> Result<PinnedHostBuf> {
        match self.0.take() {
            Some(OffloadedInner::Pinned(b)) => Ok(b),
            Some(OffloadedInner::Nvme { path, len, hash }) => {
                struct RemoveOnDrop(PathBuf);
                impl Drop for RemoveOnDrop {
                    fn drop(&mut self) {
                        if !self.0.as_os_str().is_empty() {
                            let _ = std::fs::remove_file(&self.0);
                        }
                    }
                }
                let _cleanup = RemoveOnDrop(path.clone());
                let mut buf = PinnedHostBuf::alloc(len)?;
                let mut f = std::fs::File::open(&path)?;
                f.read_exact(buf.as_mut_slice())?;
                ensure!(hash_large(buf.as_mut_slice()) == hash, "the saved state of the paused request is damaged");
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
    /// Pool clock when the page was last pinned, released or registered. Pages touched by the same
    /// operation share one value.
    last_used: u64,
    /// Index within the prefix that registered the page.
    depth: u32,
}

struct RadixEntry {
    phys_page: i32,
    tokens: [u32; PAGE_SIZE],
    abl_on: bool,
    media_spans: Vec<MediaSpanIdentity>,
}

pub struct SwaPrefixSnapshot {
    pub prefix_hash: u64,
    pub prefix_len: usize,
    /// Smallest logical token position whose SWA K/V entry is still intact inside `swa_pinned`
    /// (advanced on EVERY physical ring write, including rejected speculative verify rows!).
    pub earliest_valid_pos: usize,
    pub abl_on: bool,
    pub media_spans: Vec<MediaSpanIdentity>,
    pub tokens: Vec<u32>,
    pub page_hashes: Vec<u64>,
    pub swa_pinned: PinnedHostBuf,
    /// Optional 50 MiB pinned DFlash 2 drafter tap ring for instant full-speed Turn 2+ DFlash!
    pub dflash_pinned: Option<PinnedHostBuf>,
    /// Position up to which the drafter ring was filled. It may be past `prefix_len`.
    pub dflash_end: usize,
    /// The pool's `aging` value when this entry was last used; see `eviction_order`.
    credit: usize,
    /// Optional live GPU SWA slot holding this exact clean prefix for 0.11 ms D2D forking (#3)!
    pub live_gpu_slot: Option<usize>,
    pub last_used: Instant,
}

impl SwaPrefixSnapshot {
    /// Leading pages this entry has in common with `other`. Page hashes are chained, so the first
    /// difference is also the last word.
    pub(crate) fn common_pages(&self, other: &[u64]) -> usize {
        let n = self.page_hashes.len().min(other.len());
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if self.page_hashes[mid - 1] == other[mid - 1] { lo = mid } else { hi = mid - 1 }
        }
        lo
    }

    /// Whether the ring still holds the window that a prefix of `pages` pages needs.
    fn covers(&self, pages: usize) -> bool {
        pages > 0 && self.earliest_valid_pos <= (pages * PAGE_SIZE + 1).saturating_sub(SWA_WINDOW)
    }

    /// Whether a prompt that starts with the pages `prefix` can continue from this entry.
    fn serves(&self, prefix: &[u64]) -> bool {
        self.common_pages(prefix) == prefix.len() && self.covers(prefix.len())
    }

    /// The drafter ring, if it still holds the window before position `at`. It has `slack` more positions than that.
    fn drafter_ring(&self, at: usize, slack: usize) -> Option<&PinnedHostBuf> {
        self.dflash_pinned.as_ref().filter(|_| ring_covers(self.dflash_end, at, slack))
    }
}

/// Whether a ring that was filled up to `end` still has the whole window before `at`.
fn ring_covers(end: usize, at: usize, slack: usize) -> bool {
    end >= at && (end <= at + slack || end <= SWA_WINDOW + slack)
}

/// Entries kept in RAM: 97.5 MiB each, plus 50 MiB with the drafter's ring.
pub const MAX_SWA_SNAPSHOTS: usize = 48;

/// Unified Paged Global KV Pool (64-token blocks over the 1M-token Planar-uint4 GPU pool -> 0 GiB extra VRAM!)
/// + Block-Granular Radix Prefix Cache + Pinned DDR4 SWA Prefix Snapshots + Direct GPU-to-GPU D2D SWA Forking!
pub struct PagedKvPool {
    pub total_pages: usize,
    pub max_swa_slots: usize,
    pages: Vec<PageMeta>,
    /// Pages with `ref_count > 0`.
    n_pinned: usize,
    clock: u64,
    /// Lowest first, so that text stays at the front of the pool and the end can be lent.
    free_pages: BTreeSet<i32>,
    /// Pages from here on are lent to the picture encoder, `total_pages` if none are. They are neither free nor
    /// cached, but count as available, because `alloc_pages` takes them back before it evicts any usable text.
    /// The encoder reads this to see which of its layers are still there.
    lent_from: Arc<AtomicUsize>,
    /// Where lending may start, ascending: the first page lent with all of the encoder's layers, then with half.
    lend_steps: Vec<usize>,
    radix: HashMap<u64, RadixEntry>,
    free_swa_slots: VecDeque<usize>,
    swa_snapshots: HashMap<(u64, usize), SwaPrefixSnapshot>,
    max_swa_snapshots: usize,
    /// Rises to the value of each evicted entry, so that entries nobody uses lose out eventually.
    aging: usize,
    /// Page hashes of the fast lane's prefixes, oldest first. See `protect_prefix`.
    protected: VecDeque<Vec<u64>>,
    /// Positions a ring holds on top of the window: 512, or `ubatch` if that is less.
    pub ring_slack: usize,
}

impl PagedKvPool {
    pub fn new(max_ctx: usize, max_swa_slots: usize) -> Self {
        let total_pages = max_ctx / PAGE_SIZE;
        let pages = (0..total_pages)
            .map(|_| PageMeta { ref_count: 0, prefix_hash: None, last_used: 0, depth: 0 })
            .collect();
        let free_pages = (0..total_pages as i32).collect();
        let free_swa_slots = (0..max_swa_slots).collect();
        Self {
            total_pages,
            max_swa_slots,
            pages,
            n_pinned: 0,
            clock: 0,
            free_pages,
            lent_from: Arc::new(AtomicUsize::new(total_pages)),
            lend_steps: Vec::new(),
            radix: HashMap::new(),
            free_swa_slots,
            swa_snapshots: HashMap::new(),
            max_swa_snapshots: MAX_SWA_SNAPSHOTS,
            aging: 0,
            protected: VecDeque::new(),
            ring_slack: 512,
        }
    }

    /// Keep the prefix `tokens` cached for as long as anything else can be evicted instead.
    ///
    /// The fast lane repeats one long prefix (a voice assistant's instructions and devices) with long
    /// breaks in between. Going by age alone, a busy research agent would push it out within minutes, and
    /// the next short question would take seconds.
    pub fn protect_prefix(&mut self, tokens: &[u32], media_spans: &[MediaSpanIdentity], abl_on: bool) {
        let pages = tokens.len() / PAGE_SIZE;
        if pages == 0 || pages > MAX_PROTECTED_PAGES {
            return;
        }
        let end = pages * PAGE_SIZE;
        let spans: Vec<_> = media_spans.iter().copied().filter(|m| m.start_pos < end).collect();
        let hashes = compute_page_hashes_ex(&tokens[..end], &spans, abl_on);
        if !hashes.iter().all(|h| self.radix.contains_key(h)) {
            return;
        }
        self.protected.retain(|p| *p != hashes);
        self.protected.push_back(hashes);
        if self.protected.len() > MAX_PROTECTED {
            self.protected.pop_front();
        }
    }

    /// Tokens that would have to be read again if entry `key` were gone and its prompt came back.
    fn reread_cost(&self, key: &(u64, usize)) -> usize {
        let snap = &self.swa_snapshots[key];
        let kept = self
            .swa_snapshots
            .iter()
            .filter(|(k, _)| *k != key)
            .filter_map(|(_, other)| Some(other.common_pages(&snap.page_hashes)).filter(|&n| other.covers(n)))
            .max()
            .unwrap_or(0);
        (snap.page_hashes.len() - kept) * PAGE_SIZE
    }

    /// Whether `key` is the last entry from which a protected prefix can continue.
    fn is_last_of_protected(&self, key: &(u64, usize)) -> bool {
        self.protected.iter().any(|p| {
            self.swa_snapshots[key].serves(p) && !self.swa_snapshots.iter().any(|(k, s)| k != key && s.serves(p))
        })
    }

    /// The entry to give up when the cache is full: `(key, its value)`.
    ///
    /// An entry is worth what re-reading it would cost, plus the pool's age when it was last used
    /// (GreedyDual). By age alone, two dozen one-line questions would push out an 85,000-token chat.
    fn eviction_order(&self) -> Option<((u64, usize), usize)> {
        self.swa_snapshots
            .iter()
            .map(|(k, s)| (self.is_last_of_protected(k), s.credit + self.reread_cost(k), s.last_used, *k))
            .min()
            .map(|(_, value, _, key)| (key, value))
    }

    pub fn reset(&mut self) {
        for p in &mut self.pages {
            p.ref_count = 0;
            p.prefix_hash = None;
        }
        self.n_pinned = 0;
        self.lent_from.store(self.total_pages, Ordering::Relaxed);
        self.free_pages = (0..self.total_pages as i32).collect();
        self.radix.clear();
        self.swa_snapshots.clear();
        self.protected.clear();
        self.free_swa_slots.clear();
        for s in 0..self.max_swa_slots {
            self.free_swa_slots.push_back(s);
        }
    }

    /// Take a free slot, if possible one that doesn't still hold a prefix others could copy.
    pub fn alloc_swa_slot(&mut self) -> Option<usize> {
        let live = |slot: usize| self.swa_snapshots.values().any(|s| s.live_gpu_slot == Some(slot));
        let at = self.free_swa_slots.iter().position(|&s| !live(s)).unwrap_or(0);
        self.free_swa_slots.remove(at)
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
        self.n_pinned
    }

    /// Number of pages currently available immediately OR evictable from unpinned Radix entries.
    pub fn unpinned_page_count(&self) -> usize {
        self.total_pages.saturating_sub(self.pinned_page_count())
    }

    /// Pages that hold nothing, so that using them costs no cached prefix.
    pub fn free_page_count(&self) -> usize {
        self.free_pages.len() + self.total_pages - self.first_lent()
    }

    fn first_lent(&self) -> usize {
        self.lent_from.load(Ordering::Relaxed)
    }

    /// Allow lending in these steps, see `lend_steps`. Returns where the lent pages begin, kept up to date.
    pub(crate) fn allow_lending(&mut self, steps: Vec<usize>) -> Arc<AtomicUsize> {
        debug_assert!(steps.is_sorted() && steps.iter().all(|&s| s < self.total_pages));
        while self.take_back() {}
        self.lend_steps = steps;
        Arc::clone(&self.lent_from)
    }

    /// Lend as many pages as possible without giving up text that could be used again. Returns whether more are lent
    /// than before. The borrower must first have forgotten what it had in pages that were taken back since.
    pub(crate) fn lend(&mut self) -> bool {
        let lent = self.first_lent();
        let mut usable = None;
        for floor in self.lend_steps.clone().into_iter().take_while(|&floor| floor < lent) {
            let wanted = &self.pages[floor..lent];
            if wanted.iter().any(|m| m.ref_count > 0) {
                continue;
            }
            if wanted.iter().any(|m| m.prefix_hash.is_some()) {
                let usable = usable.get_or_insert_with(|| self.usable_hashes());
                if wanted.iter().any(|m| m.prefix_hash.is_some_and(|h| usable.contains(&h))) {
                    continue;
                }
            }
            for meta in &mut self.pages[floor..lent] {
                if let Some(h) = meta.prefix_hash.take() {
                    self.radix.remove(&h);
                }
            }
            self.free_pages.split_off(&(floor as i32));
            self.lent_from.store(floor, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Take the pages of one step back. Returns false if none are lent.
    fn take_back(&mut self) -> bool {
        let lent = self.first_lent();
        if lent == self.total_pages {
            return false;
        }
        let next = self.lend_steps.iter().copied().find(|&s| s > lent).unwrap_or(self.total_pages);
        self.free_pages.extend(lent as i32..next as i32);
        self.lent_from.store(next, Ordering::Relaxed);
        eprintln!(
            "[glimmer-vision] Text gets room for {} more tokens: {} the picture encoder leaves the GPU",
            (next - lent) * PAGE_SIZE,
            if next == self.total_pages { "all of" } else { "half of" }
        );
        true
    }

    /// Hashes of the pages from which a prompt could still continue. A cached page without an entry in
    /// `swa_snapshots` is never matched.
    fn usable_hashes(&self) -> HashSet<u64> {
        self.swa_snapshots.values().flat_map(|s| &s.page_hashes).chain(self.protected.iter().flatten()).copied().collect()
    }

    /// Free the cached pages that no prompt can use any more.
    fn free_unusable(&mut self) {
        let usable = self.usable_hashes();
        for (i, meta) in self.pages.iter_mut().enumerate().filter(|(_, m)| m.ref_count == 0) {
            if let Some(h) = meta.prefix_hash.filter(|h| !usable.contains(h)) {
                meta.prefix_hash = None;
                self.radix.remove(&h);
                self.free_pages.insert(i as i32);
            }
        }
    }

    /// Pin the cached pages of a text prefix, if all of them are there.
    pub fn pin_cached_pages(&mut self, tokens: &[u32], abl_on: bool) -> Option<Vec<i32>> {
        let cached = |(h, page): (&u64, &[u32])| {
            let e = self.radix.get(h)?;
            (e.tokens == *page && e.abl_on == abl_on && e.media_spans.is_empty()).then_some(e.phys_page)
        };
        let hashes = compute_page_hashes_ex(tokens, &[], abl_on);
        let pages: Vec<i32> = hashes.iter().zip(tokens.chunks_exact(PAGE_SIZE)).map(cached).collect::<Option<_>>()?;
        self.pin(&pages);
        Some(pages)
    }

    fn pin(&mut self, pages: &[i32]) {
        let now = self.tick();
        for &pid in pages {
            let meta = &mut self.pages[pid as usize];
            self.n_pinned += usize::from(meta.ref_count == 0);
            meta.ref_count += 1;
            meta.last_used = now;
        }
    }

    pub fn can_alloc_pages(&self, needed: usize) -> bool {
        self.unpinned_page_count() >= needed
    }

    pub fn cached_radix_pages(&self) -> usize {
        self.radix.len()
    }

    /// True if an exact-length SWA snapshot with matching `(end_hash, prefix_len, abl_on)` already exists.
    pub fn has_exact_swa_snapshot(
        &self,
        tokens: &[u32],
        media_spans: &[MediaSpanIdentity],
        abl_on: bool,
    ) -> bool {
        let n_full = tokens.len() / PAGE_SIZE;
        if n_full == 0 {
            return false;
        }
        let prefix_len = n_full * PAGE_SIZE;
        let clamped: Vec<MediaSpanIdentity> = media_spans
            .iter()
            .copied()
            .filter(|m| m.start_pos < prefix_len)
            .collect();
        let hashes = compute_page_hashes_ex(&tokens[..prefix_len], &clamped, abl_on);
        let Some(&end_h) = hashes.last() else { return false };
        self.swa_snapshots
            .get(&(end_h, prefix_len))
            // After an eviction the snapshot is still here, but useless until its pages are back.
            .is_some_and(|s| s.abl_on == abl_on && s.page_hashes.iter().all(|h| self.radix.contains_key(h)))
    }

    /// Evict any SWA ring snapshot whose underlying Global Radix pages have been evicted from `self.radix`,
    /// returning their pinned DDR4 buffers so the caller can recycle them back into `swa_pinned_pool`.
    pub fn prune_orphaned_swa_snapshots(&mut self) -> Vec<PinnedHostBuf> {
        let dead_keys: Vec<(u64, usize)> = self
            .swa_snapshots
            .iter()
            .filter(|(_, snap)| !snap.page_hashes.iter().all(|h| self.radix.contains_key(h)))
            .map(|(k, _)| *k)
            .collect();
        let mut freed = Vec::with_capacity(dead_keys.len());
        for k in dead_keys {
            if let Some(old) = self.swa_snapshots.remove(&k) {
                freed.push(old.swa_pinned);
                freed.extend(old.dflash_pinned);
            }
        }
        freed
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

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Allocate `n` physical pages, or none. Uses free pages first, then evicts cached ones in a single
    /// pass: least recently used first and, within one conversation, from the end. (Without its start,
    /// the rest of a cached conversation could never be matched again.)
    pub fn alloc_pages(&mut self, n: usize) -> Result<Vec<i32>> {
        if !self.can_alloc_pages(n) {
            bail!(
                "PagedKvPool exhausted: need {n} more pages ({} available out of {})",
                self.unpinned_page_count(),
                self.total_pages
            );
        }
        // While pages are lent: first what is of no use to anybody, then the lent ones. Reading text again takes
        // longer than sending the encoder's layers again.
        if self.free_pages.len() < n && self.first_lent() < self.total_pages {
            self.free_unusable();
            while self.free_pages.len() < n && self.take_back() {}
        }
        let mut out: Vec<i32> = std::iter::from_fn(|| self.free_pages.pop_first()).take(n).collect();
        let evict = n - out.len();
        if evict > 0 {
            let protected: HashSet<u64> = self.protected.iter().flatten().copied().collect();
            let mut cached: Vec<(bool, u64, std::cmp::Reverse<u32>, i32)> = self
                .pages
                .iter()
                .enumerate()
                .filter(|(_, m)| m.ref_count == 0)
                .filter_map(|(i, m)| {
                    let hash = m.prefix_hash?;
                    Some((protected.contains(&hash), m.last_used, std::cmp::Reverse(m.depth), i as i32))
                })
                .collect();
            ensure!(cached.len() >= evict, "internal error: page pool lost track of its free pages");
            cached.select_nth_unstable(evict - 1);
            out.extend(cached[..evict].iter().map(|c| c.3));
        }
        let now = self.tick();
        for &pid in &out {
            let meta = &mut self.pages[pid as usize];
            if let Some(h) = meta.prefix_hash.take() {
                self.radix.remove(&h);
            }
            meta.ref_count = 1;
            meta.last_used = now;
        }
        self.n_pinned += n;
        Ok(out)
    }

    /// Decrement refcount on all pages owned by a finished or offloaded sequence.
    pub fn release_pages(&mut self, block_table: &[i32]) {
        let now = self.tick();
        for &pid in block_table {
            let meta = &mut self.pages[pid as usize];
            if meta.ref_count > 0 {
                meta.ref_count -= 1;
                meta.last_used = now;
                if meta.ref_count == 0 {
                    self.n_pinned -= 1;
                    if meta.prefix_hash.is_none() {
                        self.free_pages.insert(pid);
                    }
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
        let default_earliest = tokens.len().saturating_sub(2560);
        let _ = self.register_prefix_full(
            tokens,
            block_table,
            swa_pinned,
            live_gpu_slot,
            None,
            default_earliest,
            false,
            &[],
        );
    }

    /// Full registration with explicit `earliest_valid_pos` (accounting for ALL physical SWA writes
    /// including rejected speculative rows!), `abl_on` execution mode, and ordered `media_spans`!
    /// `tokens` may extend past the last full page; the drafter's ring is taken to end there.
    /// Returns every buffer this replaced, for `HybridKvCache::recycle_pinned`: allocating pinned
    /// memory stalls the scheduler for tens of milliseconds.
    #[allow(clippy::too_many_arguments)]
    pub fn register_prefix_full(
        &mut self,
        tokens: &[u32],
        block_table: &[i32],
        swa_pinned: PinnedHostBuf,
        live_gpu_slot: Option<usize>,
        dflash_pinned: Option<PinnedHostBuf>,
        earliest_valid_pos: usize,
        abl_on: bool,
        media_spans: &[MediaSpanIdentity],
    ) -> Vec<PinnedHostBuf> {
        let mut unused = Vec::new();
        let n_full = (tokens.len() / PAGE_SIZE).min(block_table.len());
        if n_full == 0 {
            unused.push(swa_pinned);
            unused.extend(dflash_pinned);
            return unused;
        }
        let prefix_len = n_full * PAGE_SIZE;
        let clamped_media: Vec<MediaSpanIdentity> = media_spans
            .iter()
            .copied()
            .filter(|m| m.start_pos < prefix_len)
            .collect();
        let hashes = compute_page_hashes_ex(&tokens[..prefix_len], &clamped_media, abl_on);
        let now = self.tick();
        for p in 0..n_full {
            let h = hashes[p];
            let pid = block_table[p];
            let mut arr = [0u32; PAGE_SIZE];
            arr.copy_from_slice(&tokens[p * PAGE_SIZE..(p + 1) * PAGE_SIZE]);
            let p_media = page_media_spans(p, &clamped_media);

            if !self.radix.contains_key(&h) {
                let meta = &mut self.pages[pid as usize];
                if meta.prefix_hash.is_none() {
                    meta.prefix_hash = Some(h);
                    meta.last_used = now;
                    meta.depth = p as u32;
                    self.radix.insert(
                        h,
                        RadixEntry {
                            phys_page: pid,
                            tokens: arr,
                            abl_on,
                            media_spans: p_media,
                        },
                    );
                }
            }
        }
        let end_hash = *hashes.last().unwrap();

        if let Some(slot) = live_gpu_slot {
            self.invalidate_live_gpu_slot(slot);
        }

        let key = (end_hash, prefix_len);
        let (mut dflash_pinned, mut dflash_end) = (dflash_pinned, tokens.len());
        if let Some(old) = self.swa_snapshots.remove(&key) {
            unused.push(old.swa_pinned);
            // A ring for the same prefix stays useful if the new entry comes without one.
            if dflash_pinned.is_none() {
                (dflash_pinned, dflash_end) = (old.dflash_pinned, old.dflash_end);
            } else {
                unused.extend(old.dflash_pinned);
            }
        } else if self.swa_snapshots.len() >= self.max_swa_snapshots {
            if let Some((victim, value)) = self.eviction_order() {
                self.aging = self.aging.max(value);
                if let Some(old) = self.swa_snapshots.remove(&victim) {
                    unused.push(old.swa_pinned);
                    unused.extend(old.dflash_pinned);
                }
            }
        }
        self.swa_snapshots.insert(
            key,
            SwaPrefixSnapshot {
                prefix_hash: end_hash,
                prefix_len,
                earliest_valid_pos,
                abl_on,
                media_spans: clamped_media,
                tokens: tokens[..prefix_len].to_vec(),
                page_hashes: hashes,
                swa_pinned,
                dflash_pinned,
                dflash_end,
                credit: self.aging,
                live_gpu_slot,
                last_used: Instant::now(),
            },
        );
        unused
    }

    /// Backwards-compatible text-only (`abl_on=false`, no media) prefix matcher.
    pub fn match_and_pin_prefix(
        &mut self,
        prompt_tokens: &[u32],
        swa_ring: usize,
        swa_window: usize,
    ) -> Option<(usize, Vec<i32>, (u64, usize), Option<usize>)> {
        let (n, pages, key, live, _) =
            self.match_and_pin_prefix_ex(prompt_tokens, &[], false, swa_ring, swa_window)?;
        Some((n, pages, key, live))
    }

    /// Find the longest cached prefix of `prompt_tokens` (leaving at least 1 token to run forward!)
    /// that has:
    /// 1. All Global Radix pages intact with matching tokens, `abl_on`, and full 128-bit `media_spans`;
    /// 2. An SWA ring snapshot whose `earliest_valid_pos <= first_needed` (guaranteeing NO position
    ///    in the next query's sliding window `[(p_len + 1 - swa_window) .. p_len)` was overwritten,
    ///    even after rejected speculative rows or repeated branches-of-branches!).
    ///
    /// Pins matched Global pages (`ref_count += 1`) and returns
    /// `(matched_len, pinned_pages, swa_key, live_gpu_slot, inherited_earliest_valid_pos)`.
    pub fn match_and_pin_prefix_ex(
        &mut self,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpanIdentity],
        abl_on: bool,
        _swa_ring: usize,
        swa_window: usize,
    ) -> Option<(usize, Vec<i32>, (u64, usize), Option<usize>, usize)> {
        let usable = prompt_tokens.len().saturating_sub(1);
        let max_pages = usable / PAGE_SIZE;
        if max_pages == 0 || self.swa_snapshots.is_empty() {
            return None;
        }
        let hashes = compute_page_hashes_ex(&prompt_tokens[..max_pages * PAGE_SIZE], media_spans, abl_on);

        for n_p in (1..=max_pages).rev() {
            let end_h = hashes[n_p - 1];
            let p_len = n_p * PAGE_SIZE;
            // The next token prefilled at position `p_len` attends over `[first_needed .. p_len]`.
            let first_needed = (p_len + 1).saturating_sub(swa_window);

            // Any entry of this length or longer will do if its ring still reaches back far enough. Take
            // one with the drafter's state if there is one, then one that is still on the GPU.
            let Some(swa_key) = self
                .swa_snapshots
                .iter()
                .filter(|(_, s)| {
                    s.abl_on == abl_on
                        && s.page_hashes.get(n_p - 1) == Some(&end_h)
                        && s.earliest_valid_pos <= first_needed
                })
                .max_by_key(|(_, s)| (s.drafter_ring(p_len, self.ring_slack).is_some(), s.live_gpu_slot.is_some(), s.last_used))
                .map(|(k, _)| *k)
            else {
                continue;
            };

            let mut matched_pages = Vec::with_capacity(n_p);
            let mut all_ok = true;
            for p in 0..n_p {
                let h = hashes[p];
                let slice = &prompt_tokens[p * PAGE_SIZE..(p + 1) * PAGE_SIZE];
                let expected_media = page_media_spans(p, media_spans);
                match self.radix.get(&h) {
                    Some(entry)
                        if entry.tokens == slice
                            && entry.abl_on == abl_on
                            && entry.media_spans == expected_media =>
                    {
                        matched_pages.push(entry.phys_page);
                    }
                    _ => {
                        all_ok = false;
                        break;
                    }
                }
            }
            if all_ok {
                self.pin(&matched_pages);
                let aging = self.aging;
                let (live_slot, inherited_earliest) =
                    if let Some(snap) = self.swa_snapshots.get_mut(&swa_key) {
                        snap.last_used = Instant::now();
                        snap.credit = aging;
                        (snap.live_gpu_slot, snap.earliest_valid_pos)
                    } else {
                        (None, 0)
                    };
                return Some((p_len, matched_pages, swa_key, live_slot, inherited_earliest));
            }
        }
        None
    }

    pub fn get_swa_snapshot(&self, key: &(u64, usize)) -> Option<&PinnedHostBuf> {
        self.swa_snapshots.get(key).map(|s| &s.swa_pinned)
    }

    /// Correct where the drafter's ring of the text entry for `tokens` ends, after loading it from disk.
    pub fn set_dflash_end(&mut self, tokens: &[u32], abl_on: bool, end: usize) {
        let hashes = compute_page_hashes_ex(tokens, &[], abl_on);
        let key = hashes.last().map(|&h| (h, hashes.len() * PAGE_SIZE));
        if let Some(snap) = key.and_then(|k| self.swa_snapshots.get_mut(&k)) {
            snap.dflash_end = end;
        }
    }

    /// The drafter's ring stored with `key`, if it can continue from position `at`.
    pub fn get_dflash_snapshot(&self, key: &(u64, usize), at: usize) -> Option<&PinnedHostBuf> {
        self.swa_snapshots.get(key).and_then(|s| s.drafter_ring(at, self.ring_slack))
    }

    /// Ensure `block_table` has enough allocated physical pages to cover `total_tokens` positions.
    /// On failure, allocates nothing.
    pub fn ensure_pages(&mut self, block_table: &mut Vec<i32>, total_tokens: usize) -> Result<()> {
        let needed = (total_tokens + PAGE_SIZE - 1) / PAGE_SIZE;
        ensure!(needed <= self.total_pages, "sequence length {total_tokens} exceeds max_ctx");
        if block_table.len() >= needed {
            return Ok(());
        }
        block_table.extend(self.alloc_pages(needed - block_table.len())?);
        Ok(())
    }

    /// Up to `max_entries` entries to save on shutdown, each with its pages, the most important first: the
    /// fast lane's prefixes, then the most recent. Every turn of a chat adds entries, so only a few per chat
    /// are taken, and second ones only after the first of every chat.
    pub fn export_intact_snapshots(&self, max_entries: usize) -> Vec<(&SwaPrefixSnapshot, Vec<i32>)> {
        let mut snaps: Vec<_> = self
            .swa_snapshots
            .values()
            .map(|s| (self.protected.iter().any(|p| s.serves(p)), s.last_used, s))
            .collect();
        snaps.sort_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
        // With the number of earlier entries from the same chat.
        let mut out: Vec<(usize, &SwaPrefixSnapshot, Vec<i32>)> = Vec::new();
        for (_, _, s) in snaps {
            // Do not persist multimodal snapshots to disk since synthetic media embeddings are ephemeral.
            if !s.media_spans.is_empty() {
                continue;
            }
            let same_chat = |o: &SwaPrefixSnapshot| {
                2 * s.common_pages(&o.page_hashes) > s.page_hashes.len().max(o.page_hashes.len())
            };
            let earlier = out.iter().filter(|(_, o, _)| same_chat(o)).count();
            if earlier >= MAX_SAVED_PER_CHAT {
                continue;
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
                out.push((earlier, s, pages));
            }
        }
        out.sort_by_key(|(earlier, ..)| *earlier);
        out.truncate(max_entries);
        out.into_iter().map(|(_, s, pages)| (s, pages)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_ring_covers_less() {
        for slack in [32usize, 128, 512] {
            let ring = SWA_WINDOW + slack;
            for at in [100usize, 2048, 5000] {
                for end in at.saturating_sub(5)..at + 700 {
                    // The oldest position that was not written over.
                    let oldest = end.saturating_sub(ring);
                    let covered = end >= at && oldest <= at.saturating_sub(SWA_WINDOW);
                    assert_eq!(ring_covers(end, at, slack), covered, "at {at}, filled to {end}, slack {slack}");
                }
            }
        }
    }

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

    #[test]
    fn ensure_pages_oom_rollback_leaks_zero_pages() {
        let mut pool = PagedKvPool::new(128, 1); // 2 physical pages total
        let mut bt = Vec::new();
        assert!(pool.ensure_pages(&mut bt, 192).is_err());
        assert!(bt.is_empty(), "block_table must stay empty on OOM");
        assert!(pool.can_alloc_pages(2), "zero pages may be leaked on ensure_pages failure");
        assert!(pool.ensure_pages(&mut bt, 128).is_ok());
        assert_eq!(bt.len(), 2);
        pool.release_pages(&bt);
        assert!(pool.can_alloc_pages(2));
    }

    #[test]
    fn swa_validity_rejects_overwritten_ring_on_subprefix_and_exact_match() {
        // Reproduces exact SWA ring overwrite boundary:
        // swa_ring = 2560, swa_window = 2048, committed length = 4606,
        // 16 rejected verify rows wrote through pos 4622 -> earliest_valid_pos = 4622 - 2560 = 2062.
        let mut pool = PagedKvPool::new(16_384, 2);
        let tokens: Vec<u32> = (0..4606u32).collect();
        let mut bt = Vec::new();
        pool.ensure_pages(&mut bt, tokens.len()).unwrap();
        pool.register_prefix_full(
            &tokens,
            &bt,
            PinnedHostBuf::empty_for_test(),
            None,
            None,
            2062, // earliest_valid_pos after 16 rejected verify rows
            false,
            &[],
        );
        pool.release_pages(&bt);

        // Sub-prefix query at 4097 tokens (matches 4096): needs SWA back to 4097 - 2048 = 2049 < 2062 -> MUST MISS!
        let mut q_sub = tokens[..4096].to_vec();
        q_sub.push(999_999);
        assert!(
            pool.match_and_pin_prefix_ex(&q_sub, &[], false, 2560, 2048).is_none(),
            "sub-prefix needing overwritten SWA position 2049 must be rejected when earliest_valid_pos=2062"
        );

        // Full query at 4607 tokens (matches page-aligned 4544 = 71*64): needs SWA back to 4545 - 2048 = 2497 >= 2062 -> MUST HIT!
        let mut q_full = tokens.clone();
        q_full.push(999_999);
        let hit = pool
            .match_and_pin_prefix_ex(&q_full, &[], false, 2560, 2048)
            .expect("query whose SWA window starts at 2497 >= 2062 must hit");
        assert_eq!(hit.0, 4544);
        assert_eq!(hit.4, 2062);
        pool.release_pages(&hit.1);
    }

    #[test]
    fn media_span_identity_and_abl_flag_prevent_prefix_aliasing() {
        let mut pool = PagedKvPool::new(4096, 2);
        let tokens: Vec<u32> = (0..256u32).collect();
        let span_a = vec![MediaSpanIdentity {
            start_pos: 10,
            n_tokens: 64,
            identity: 0x1111_2222_3333_4444_5555_6666_7777_8888u128,
        }];
        let span_b = vec![MediaSpanIdentity {
            start_pos: 10,
            n_tokens: 64,
            identity: 0xAAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000_1111u128,
        }];
        let mut bt = Vec::new();
        pool.ensure_pages(&mut bt, tokens.len()).unwrap();
        pool.register_prefix_full(
            &tokens,
            &bt,
            PinnedHostBuf::empty_for_test(),
            None,
            None,
            0,
            false,
            &span_a,
        );
        pool.release_pages(&bt);

        let mut query = tokens.clone();
        query.push(777);

        // Different 128-bit media identity with identical token IDs -> MUST MISS!
        assert!(
            pool.match_and_pin_prefix_ex(&query, &span_b, false, 2560, 2048).is_none(),
            "distinct 128-bit media identities must never alias even with identical synthetic token IDs"
        );
        // Same media identity, wrong abl_on -> MUST MISS!
        assert!(
            pool.match_and_pin_prefix_ex(&query, &span_a, true, 2560, 2048).is_none(),
            "abl_on=true query must not reuse abl_on=false KV prefix"
        );
        // Same media identity + same abl_on -> MUST HIT!
        let hit = pool
            .match_and_pin_prefix_ex(&query, &span_a, false, 2560, 2048)
            .expect("matching media identity and abl_on must hit");
        assert_eq!(hit.0, 256);
        pool.release_pages(&hit.1);
    }

    fn register(pool: &mut PagedKvPool, tokens: &[u32]) -> Vec<i32> {
        let mut bt = Vec::new();
        pool.ensure_pages(&mut bt, tokens.len()).unwrap();
        pool.register_prefix_full(tokens, &bt, PinnedHostBuf::empty_for_test(), None, None, 0, false, &[]);
        bt
    }

    #[test]
    fn eviction_removes_the_oldest_chat_first_and_from_its_end() {
        let mut pool = PagedKvPool::new(8 * 64, 1);
        let old: Vec<u32> = (0..4 * 64).collect();
        let new: Vec<u32> = (1000..1000 + 4 * 64).collect();
        let old_bt = register(&mut pool, &old);
        pool.release_pages(&old_bt);
        let new_bt = register(&mut pool, &new);
        pool.release_pages(&new_bt);

        let taken = pool.alloc_pages(3).unwrap();
        let mut want = old_bt[1..].to_vec();
        want.sort_unstable();
        let mut got = taken.clone();
        got.sort_unstable();
        assert_eq!(got, want, "the start of the old chat and all of the new one must survive");
        assert_eq!(pool.pinned_page_count(), 3);
        // The old chat's first page can still be matched with a snapshot of that length.
        assert!(pool.radix.contains_key(&compute_page_hashes(&old)[0]));
        pool.release_pages(&taken);
        assert_eq!(pool.pinned_page_count(), 0);
    }

    #[test]
    fn a_prompt_is_saved_again_after_its_pages_were_evicted() {
        let mut pool = PagedKvPool::new(4 * 64, 1);
        let tokens: Vec<u32> = (0..4 * 64).collect();
        let bt = register(&mut pool, &tokens);
        assert!(pool.has_exact_swa_snapshot(&tokens, &[], false));
        pool.release_pages(&bt);
        let taken = pool.alloc_pages(1).unwrap();
        assert!(!pool.has_exact_swa_snapshot(&tokens, &[], false), "a snapshot without its pages is useless");
        pool.release_pages(&taken);
    }

    #[test]
    fn pinned_count_matches_a_full_scan() {
        for lending in [false, true] {
            random_use(lending);
        }
    }

    fn random_use(lending: bool) {
        let mut pool = PagedKvPool::new(64 * 64, 2);
        if lending {
            pool.allow_lending(vec![20, 40]);
        }
        let mut positions = HashSet::new();
        let mut held: Vec<Vec<i32>> = Vec::new();
        let mut seed = 5u64;
        for step in 0..2000u32 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let r = (seed >> 33) as usize;
            match r % 4 {
                0 if !held.is_empty() => {
                    let bt = held.swap_remove(r / 4 % held.len());
                    pool.release_pages(&bt);
                }
                1 => {
                    // Few distinct prompts, so that pages are shared between requests.
                    let start = (r / 4 % 5) as u32 * 10_000;
                    let tokens: Vec<u32> = (start..start + 65 + (r / 32 % 400) as u32).collect();
                    if let Some(hit) = pool.match_and_pin_prefix_ex(&tokens, &[], false, 2560, 2048) {
                        held.push(hit.1);
                    } else if pool.can_alloc_pages(tokens.len().div_ceil(64)) {
                        held.push(register(&mut pool, &tokens));
                    }
                }
                _ => {
                    let n = r / 4 % 9;
                    let before = pool.unpinned_page_count();
                    match pool.alloc_pages(n) {
                        Ok(bt) => held.push(bt),
                        Err(_) => assert!(before < n),
                    }
                }
            }
            if lending && step % 50 == 0 {
                // All requests end, and their entries make way for others.
                held.drain(..).for_each(|bt| pool.release_pages(&bt));
                pool.swa_snapshots.clear();
            }
            if lending && r % 3 == 0 {
                pool.lend();
            }
            let lent = pool.first_lent();
            positions.insert(lent);
            assert!(pool.pages[lent..].iter().all(|p| p.ref_count == 0 && p.prefix_hash.is_none()), "step {step}: text in lent pages");
            assert!(pool.free_pages.iter().all(|&p| (p as usize) < lent), "step {step}: a page is free and lent");
            assert!(pool.radix.iter().all(|(h, e)| pool.pages[e.phys_page as usize].prefix_hash == Some(*h)), "step {step}");
            let scan = pool.pages.iter().filter(|p| p.ref_count > 0).count();
            assert_eq!(pool.pinned_page_count(), scan, "step {step}");
            let cached = pool.pages.iter().filter(|p| p.ref_count == 0 && p.prefix_hash.is_some()).count();
            assert_eq!(pool.free_page_count() + cached + scan, pool.total_pages, "step {step}: a page was lost");
        }
        assert_eq!(positions, if lending { HashSet::from([20, 40, 64]) } else { HashSet::from([64]) });
    }

    #[test]
    fn text_takes_lent_pages_back_in_steps_and_before_it_loses_anything() {
        let mut pool = PagedKvPool::new(100 * 64, 1);
        let lent_from = pool.allow_lending(vec![20, 60]);
        let at = || lent_from.load(Ordering::Relaxed);
        assert_eq!(at(), 100);
        assert!(pool.lend() && !pool.lend());
        assert_eq!((at(), pool.free_page_count(), pool.unpinned_page_count()), (20, 100, 100), "lent pages are available");

        let chat = text(1, 64 * 15);
        cache(&mut pool, &chat);
        let first = pool.alloc_pages(5).unwrap();
        assert_eq!((at(), first), (20, vec![15, 16, 17, 18, 19]), "text fills the pool from its start");
        let second = pool.alloc_pages(1).unwrap();
        assert_eq!((at(), second), (60, vec![20]));
        let third = pool.alloc_pages(40).unwrap();
        assert_eq!(at(), 100);
        assert_eq!(cached(&mut pool, &[&chat[..], &[1]].concat()), 64 * 15, "the chat is still there");

        // Pages in use can't be lent. When they are free, the last step comes first if the other is still blocked.
        assert!(!pool.lend());
        let (low, high): (Vec<i32>, Vec<i32>) = third.into_iter().partition(|&p| p < 60);
        pool.release_pages(&high);
        assert!(pool.lend());
        assert_eq!(at(), 60);
        pool.release_pages(&low);
        assert!(!pool.lend(), "page 20 is in use");
        pool.release_pages(&[20]);
        assert!(pool.lend());
        assert_eq!(at(), 20);

        // Everything at once.
        pool.alloc_pages(80).unwrap();
        assert_eq!(at(), 100);
    }

    #[test]
    fn cached_text_is_lent_only_if_nothing_can_continue_from_it() {
        let mut pool = PagedKvPool::new(100 * 64, 1);
        let lent_from = pool.allow_lending(vec![50]);
        let below = pool.alloc_pages(50).unwrap();
        let chat = text(1, 64 * 10);
        cache(&mut pool, &chat);
        assert!(!pool.lend(), "a chat in pages 50 to 59 may go on");
        pool.swa_snapshots.clear();
        assert!(pool.lend(), "without its ring nobody can use it");
        assert_eq!((pool.cached_radix_pages(), pool.free_page_count()), (0, 50));

        // The same before pages are taken back.
        pool.release_pages(&below);
        cache(&mut pool, &chat);
        pool.swa_snapshots.clear();
        pool.alloc_pages(45).unwrap();
        assert_eq!((lent_from.load(Ordering::Relaxed), pool.cached_radix_pages()), (50, 0));
        pool.reset();
        assert_eq!((lent_from.load(Ordering::Relaxed), pool.free_page_count()), (100, 100));
    }

    /// Register `tokens` the way the scheduler does after writing `tokens.len()` positions.
    fn cache(pool: &mut PagedKvPool, tokens: &[u32]) {
        let mut bt = pool
            .match_and_pin_prefix_ex(tokens, &[], false, 2560, 2048)
            .map_or(Vec::new(), |hit| hit.1);
        pool.ensure_pages(&mut bt, tokens.len()).unwrap();
        let earliest = tokens.len().saturating_sub(2560);
        pool.register_prefix_full(tokens, &bt, PinnedHostBuf::empty_for_test(), None, None, earliest, false, &[]);
        pool.release_pages(&bt);
    }

    fn cached(pool: &mut PagedKvPool, tokens: &[u32]) -> usize {
        let Some(hit) = pool.match_and_pin_prefix_ex(tokens, &[], false, 2560, 2048) else { return 0 };
        pool.release_pages(&hit.1);
        hit.0
    }

    /// `len` tokens unique to `id`.
    fn text(id: u32, len: usize) -> Vec<u32> {
        (0..len as u32).map(|i| id.wrapping_mul(1_000_003).wrapping_add(i.wrapping_mul(7)) % 199_999).collect()
    }

    /// A voice question and its answer: the same 6,600 tokens, then 120 of its own. That is more than a
    /// page, so each one makes an entry.
    fn question(n: u32) -> Vec<u32> {
        [text(1, 6600), text(1000 + n, 120)].concat()
    }

    #[test]
    fn short_questions_do_not_push_out_a_long_chat() {
        let mut pool = PagedKvPool::new(1 << 20, 16);
        let mut chat = text(2, 85_000);
        cache(&mut pool, &chat);
        for n in 0..300 {
            cache(&mut pool, &question(n));
        }
        chat.extend(text(3, 500));
        assert_eq!(pool.swa_snapshots.len(), MAX_SWA_SNAPSHOTS, "the questions must compete for space");
        assert!(cached(&mut pool, &chat) >= 84_928, "300 questions must not cost the chat its cache");
        assert!(cached(&mut pool, &question(999)) >= 6592);
        // Still, nothing stays for ever: a chat nobody continues gives way to enough newer ones.
        for id in 0..200 {
            cache(&mut pool, &text(10_000 + id, 5_000));
        }
        assert_eq!(cached(&mut pool, &chat), 0);
    }

    #[test]
    fn a_protected_prefix_survives_a_busy_agent() {
        for protect in [false, true] {
            // Room for 128K tokens, and an agent that reads far more than that between two questions.
            let mut pool = PagedKvPool::new(1 << 17, 16);
            cache(&mut pool, &question(0));
            if protect {
                pool.protect_prefix(&question(0)[..6592], &[], false);
            }
            for id in 0..40 {
                cache(&mut pool, &text(5_000 + id, 20_000));
            }
            assert_eq!(cached(&mut pool, &question(1)), if protect { 6592 } else { 0 });
        }
        // Protection must never make a request fail.
        let mut pool = PagedKvPool::new(1 << 13, 1);
        cache(&mut pool, &question(0));
        pool.protect_prefix(&question(0)[..6592], &[], false);
        assert_eq!(pool.alloc_pages(128).unwrap().len(), 128);
    }

    #[test]
    fn a_match_prefers_an_entry_that_knows_the_drafter_and_is_still_on_the_gpu() {
        let mut pool = PagedKvPool::new(1 << 16, 4);
        let buf = PinnedHostBuf::empty_for_test;
        let add = |pool: &mut PagedKvPool, tokens: &[u32], slot, ring: bool| {
            let mut bt = Vec::new();
            pool.ensure_pages(&mut bt, tokens.len()).unwrap();
            pool.register_prefix_full(tokens, &bt, buf(), slot, ring.then(buf), tokens.len().saturating_sub(2560), false, &[]);
            pool.release_pages(&bt);
        };
        add(&mut pool, &question(0)[..6592], None, false); // the end of the system prompt
        let reply = [question(1), text(77, 100)].concat();
        add(&mut pool, &reply, Some(3), true); // the end of an earlier answer
        let (len, pages, key, live, _) = pool.match_and_pin_prefix_ex(&question(2), &[], false, 2560, 2048).unwrap();
        assert_eq!((len, live), (6592, Some(3)));
        assert!(pool.get_dflash_snapshot(&key, len).is_some());
        assert!(pool.get_dflash_snapshot(&key, 4096).is_none(), "the ring no longer holds that window");
        pool.release_pages(&pages);
        assert_ne!(pool.alloc_swa_slot(), Some(3), "take a slot that holds nothing useful first");
    }

    #[test]
    fn a_restart_keeps_several_chats() {
        let mut pool = PagedKvPool::new(1 << 20, 16);
        cache(&mut pool, &question(0));
        pool.protect_prefix(&question(0)[..6592], &[], false);
        for chat in 0..3 {
            for turn in 1..=10 {
                cache(&mut pool, &text(50 + chat, 20_000 + turn * 700));
            }
        }
        let saved: Vec<usize> = pool.export_intact_snapshots(8).iter().map(|(s, _)| s.tokens[0] as usize).collect();
        assert_eq!(saved.len(), 8);
        assert_eq!(saved[0], question(0)[0] as usize, "the fast lane's prefix comes first");
        for chat in 0..3 {
            let first = text(50 + chat, 1)[0] as usize;
            assert!((1..=3).contains(&saved.iter().filter(|&&t| t == first).count()), "chat {chat}: {saved:?}");
        }
        // Saving may be cut short, so every chat gets its first entry before any gets a second.
        let first: Vec<usize> = pool.export_intact_snapshots(4).iter().map(|(s, _)| s.tokens[0] as usize).collect();
        let newest_first = [question(0)[0], text(52, 1)[0], text(51, 1)[0], text(50, 1)[0]].map(|t| t as usize);
        assert_eq!(first, newest_first);
        let last_turn = pool.export_intact_snapshots(4).iter().map(|(s, _)| s.prefix_len).max();
        assert_eq!(last_turn, Some(27_000 / 64 * 64), "and that is the most recent one");
    }

    /// A saved entry that shares its beginning with an earlier one finds those pages in the pool.
    #[test]
    fn pages_that_are_there_already_are_used_again() {
        let mut pool = PagedKvPool::new(64 * 100, 16);
        let chat = text(9, 64 * 40);
        cache(&mut pool, &chat);
        assert_eq!((pool.free_page_count(), pool.pinned_page_count()), (60, 0));
        let mut pages = pool.pin_cached_pages(&chat[..64 * 30], false).unwrap();
        assert_eq!((pages.len(), pool.free_page_count(), pool.pinned_page_count()), (30, 60, 30));
        let longer = [&chat[..64 * 30], &text(10, 64 * 5)[..]].concat();
        pages.extend(pool.alloc_pages(5).unwrap());
        pool.register_prefix_full(&longer, &pages, PinnedHostBuf::empty_for_test(), None, None, 0, false, &[]);
        pool.release_pages(&pages);
        assert_eq!((pool.free_page_count(), pool.pinned_page_count()), (55, 0));
        assert_eq!((cached(&mut pool, &[&longer[..], &[1]].concat()), cached(&mut pool, &[&chat[..], &[1]].concat())), (64 * 35, 64 * 40));
        assert_eq!(pool.pin_cached_pages(&[], false), Some(vec![]));
        assert_eq!(pool.pin_cached_pages(&text(11, 64), false), None);
        assert_eq!(pool.pin_cached_pages(&chat[..64], true), None, "the other model variant");
        assert_eq!(pool.pinned_page_count(), 0);
    }
}
