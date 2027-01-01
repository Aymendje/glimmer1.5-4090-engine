//! Room for the picture encoder's layers at the end of the text cache, as long as no text needs it.
//!
//! For a small picture, sending the layers to the GPU takes far longer than using them. They get no memory of their
//! own: `PagedKvPool` lends its last pages in up to two steps and takes them back when text grows. With both steps,
//! nearly all layers have a place, with the second one half of them, and after that none. Dropping a layer costs
//! nothing, because main memory still has it.
//!
//! A page is not one piece of memory: each global layer keeps the keys and values of its two heads, and their
//! scales, in separate planes. The last pages are therefore the ends of many planes, and each matrix has to fit into
//! one of them.

use crate::kv_cache::HybridKvCache;
use crate::paged_kv::PAGE_SIZE;
use glimmer_cuda::runtime::GpuBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Tensors of one encoder layer, in the order of `GlimmerVisionEncoder::pack_layer_into_pinned`.
pub(crate) const LAYER_TENSORS: usize = 16;
/// Text always keeps this many pages (98,304 tokens) before the encoder may have the rest.
const TEXT_PAGES: usize = 1536;
const ALIGN: usize = 256;

/// Bytes of one page in a plane of 4-bit values, and in a plane of scales.
const PAGE_BYTES: [usize; 2] = [PAGE_SIZE * 4 * 16, PAGE_SIZE * 4 * 2];

/// Place of a tensor: the global layer, which of its four buffers, and the offset there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Spot {
    layer: usize,
    buffer: usize,
    pub offset: usize,
}

impl Spot {
    pub fn buffer<'a>(&self, kv: &'a HybridKvCache) -> &'a GpuBuf {
        kv.global_buffer(self.layer, self.buffer)
    }
}

pub(crate) type Spots = [Spot; LAYER_TENSORS];

/// The memory of one head in one buffer, filled from its end.
#[derive(Clone)]
struct Plane {
    layer: usize,
    buffer: usize,
    /// Offset of its end in the buffer.
    end: usize,
    used: usize,
    page_bytes: usize,
}

#[derive(Clone)]
struct Planes {
    all: Vec<Plane>,
    /// Pages of the pool, and how many at its start must stay free.
    pages: usize,
    text_pages: usize,
}

impl Planes {
    fn new(global_layers: usize, pages: usize) -> Self {
        let mut all = Vec::new();
        for layer in 0..global_layers {
            for buffer in 0..4 {
                let page_bytes = PAGE_BYTES[buffer % 2];
                all.extend((1..=2).map(|head| Plane { layer, buffer, end: head * pages * page_bytes, used: 0, page_bytes }));
            }
        }
        Self { all, pages, text_pages: TEXT_PAGES }
    }

    /// Put `bytes` into the emptiest plane of 4-bit values (`scales`: of scales).
    fn place(&mut self, bytes: usize, scales: bool) -> Option<Spot> {
        let room = self.pages.checked_sub(self.text_pages)?;
        let bytes = bytes.next_multiple_of(ALIGN);
        let plane = self.all.iter_mut().filter(|p| (p.page_bytes == PAGE_BYTES[1]) == scales).min_by_key(|p| p.used)?;
        if plane.used + bytes > room * plane.page_bytes {
            return None;
        }
        plane.used += bytes;
        Some(Spot { layer: plane.layer, buffer: plane.buffer, offset: plane.end - plane.used })
    }

    /// Put the layers `which` into the planes, the largest tensors first. All or nothing.
    fn place_layers(&mut self, which: &[usize], sizes: &[usize; LAYER_TENSORS]) -> Option<Vec<(usize, Spots)>> {
        let mut after = self.clone();
        let mut order: Vec<usize> = (0..LAYER_TENSORS).collect();
        order.sort_by_key(|&t| std::cmp::Reverse(sizes[t]));
        let mut spots = vec![[None; LAYER_TENSORS]; which.len()];
        for t in order {
            for layer in &mut spots {
                // The planes of scales are too small for the largest matrices and just right for the others.
                layer[t] = Some(after.place(sizes[t], true).or_else(|| after.place(sizes[t], false))?);
            }
        }
        *self = after;
        Some(which.iter().zip(spots).map(|(&il, s)| (il, s.map(|spot| spot.expect("every tensor was placed")))).collect())
    }

    /// The first page that anything placed so far touches.
    fn first_page(&self) -> usize {
        self.pages - self.all.iter().map(|p| p.used.div_ceil(p.page_bytes)).max().unwrap_or(0)
    }
}

/// Where each layer goes, and which pages that takes.
pub(crate) struct Layout {
    /// By layer: its place, and the first page of the step it belongs to.
    layers: Vec<Option<(usize, Spots)>>,
    /// First page of each step, ascending: as many layers as possible, then half of them.
    pub steps: Vec<usize>,
}

impl Layout {
    /// `sizes` are the bytes of each tensor, the same in all `n` layers.
    pub fn plan(n: usize, sizes: &[usize; LAYER_TENSORS], global_layers: usize, pages: usize) -> Self {
        let mut layout = Self { layers: vec![None; n], steps: Vec::new() };
        let mut planes = Planes::new(global_layers, pages);
        // Every second layer, so that the others can be sent while these compute.
        let half: Vec<usize> = (1..n).step_by(2).collect();
        let Some(placed) = planes.place_layers(&half, sizes).filter(|p| !p.is_empty()) else { return layout };
        layout.add(planes.first_page(), placed);
        // Then as many of the others as fit. Those left out are spread evenly, for the same reason.
        let rest: Vec<usize> = (0..n).step_by(2).collect();
        for left_out in 0..rest.len() {
            let skip = |i: usize| (0..left_out).any(|k| (2 * k + 1) * rest.len() / (2 * left_out) == i);
            let more: Vec<usize> = rest.iter().enumerate().filter(|&(i, _)| !skip(i)).map(|(_, &il)| il).collect();
            if let Some(placed) = planes.place_layers(&more, sizes) {
                layout.add(planes.first_page(), placed);
                break;
            }
        }
        layout
    }

    fn add(&mut self, first_page: usize, placed: Vec<(usize, Spots)>) {
        // Both steps may end at the same page. Then they are one.
        if self.steps.first() != Some(&first_page) {
            self.steps.insert(0, first_page);
        }
        for (il, spots) in placed {
            self.layers[il] = Some((first_page, spots));
        }
    }

    pub fn count(&self) -> usize {
        self.layers.iter().flatten().count()
    }
}

/// The layers' places, and which of them hold their layer now.
pub(crate) struct Home {
    layout: Layout,
    /// First page that is lent. The pool raises it when it takes pages back.
    lent_from: Arc<AtomicUsize>,
    loaded: Vec<bool>,
}

impl Home {
    pub fn new(layout: Layout, lent_from: Arc<AtomicUsize>) -> Self {
        let loaded = vec![false; layout.layers.len()];
        Self { layout, lent_from, loaded }
    }

    /// Forget the layers whose pages were taken back. Must happen before every use and before pages are lent again,
    /// because text may have been written there in between.
    pub fn forget_taken(&mut self) {
        let lent_from = self.lent_from.load(Ordering::Relaxed);
        for (place, loaded) in self.layout.layers.iter().zip(&mut self.loaded) {
            *loaded = *loaded && place.is_some_and(|(first, _)| first >= lent_from);
        }
    }

    /// The place of layer `il`, if its pages are lent at the moment, and whether the layer is there.
    pub fn place(&self, il: usize) -> Option<(Spots, bool)> {
        let (first, spots) = self.layout.layers[il]?;
        (first >= self.lent_from.load(Ordering::Relaxed)).then_some((spots, self.loaded[il]))
    }

    pub fn set_loaded(&mut self, il: usize) {
        self.loaded[il] = true;
    }

    /// A layer that has a place now but isn't there.
    pub fn next_missing(&self) -> Option<usize> {
        (0..self.loaded.len()).find(|&il| matches!(self.place(il), Some((_, false))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The real encoder: FP16 matrices and FP32 vectors, width 1,536 and 8,960.
    fn sizes() -> [usize; LAYER_TENSORS] {
        let (d, ff) = (1536, 8960);
        let (norm, attn) = ([d * 4, d * 4], [d * d * 2, d * 4]);
        [norm, attn, attn, attn, attn, norm, [d * ff * 2, ff * 4], [ff * d * 2, d * 4]].concat().try_into().unwrap()
    }

    /// Every byte lies in the pages of the layer's step, inside one plane, and nothing overlaps.
    fn check(layout: &Layout, pages: usize) {
        let mut taken: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (first_page, spots) in layout.layers.iter().flatten() {
            for (spot, bytes) in spots.iter().zip(sizes()) {
                let plane = pages * PAGE_BYTES[spot.buffer % 2];
                let head = spot.offset / plane;
                assert!(head < 2 && spot.offset % ALIGN == 0);
                assert!(spot.offset - head * plane >= first_page * PAGE_BYTES[spot.buffer % 2], "outside its step");
                assert!(spot.offset + bytes <= (head + 1) * plane, "past the end of its plane");
                taken.push((spot.layer, spot.buffer, spot.offset, spot.offset + bytes));
            }
        }
        taken.sort_unstable();
        assert!(taken.windows(2).all(|w| (w[0].0, w[0].1) != (w[1].0, w[1].1) || w[0].3 <= w[1].2), "two tensors overlap");
    }

    #[test]
    fn nearly_all_layers_fit_next_to_a_hundred_thousand_tokens() {
        let layout = Layout::plan(50, &sizes(), 13, 16_384);
        check(&layout, 16_384);
        assert_eq!(layout.count(), 45);
        assert!(layout.steps[0] >= TEXT_PAGES, "{:?}", layout.steps);
        assert!(layout.steps.len() == 2 && layout.steps[1] * PAGE_SIZE > 440_000, "{:?}", layout.steps);
        let missing: Vec<usize> = (0..50).filter(|&il| layout.layers[il].is_none()).collect();
        assert!(missing.windows(2).all(|w| w[1] - w[0] >= 6), "sent one at a time between others: {missing:?}");
        let half = layout.layers.iter().flatten().filter(|(first, _)| *first == layout.steps[1]).count();
        assert_eq!(half, 25);
    }

    #[test]
    fn a_small_context_lends_nothing_or_what_fits() {
        for pages in [64, 1024, 1536, 2048, 4096, 8192, 10_000, 12_000, 14_000, 16_384, 32_768] {
            let layout = Layout::plan(50, &sizes(), 13, pages);
            check(&layout, pages);
            assert!(layout.steps.iter().all(|&s| (TEXT_PAGES..pages).contains(&s)), "{pages}: {:?}", layout.steps);
            assert_eq!(layout.steps.is_empty(), layout.count() == 0);
        }
        assert_eq!(Layout::plan(50, &sizes(), 13, 8192).count(), 0);
        assert_eq!(Layout::plan(50, &sizes(), 13, 32_768).count(), 50);
    }

    #[test]
    fn layers_are_forgotten_when_their_pages_are_taken() {
        let layout = Layout::plan(50, &sizes(), 13, 16_384);
        let (all, half) = (layout.steps[0], layout.steps[1]);
        let lent = Arc::new(AtomicUsize::new(16_384));
        let mut home = Home::new(layout, Arc::clone(&lent));
        assert_eq!(home.next_missing(), None, "nothing is lent");
        let load = |home: &mut Home| (0..).take_while(|_| home.next_missing().map(|il| home.set_loaded(il)).is_some()).count();
        lent.store(all, Ordering::Relaxed);
        assert_eq!(load(&mut home), 45);
        // Text takes the first step and gives it back. The other half has to be sent again.
        lent.store(half, Ordering::Relaxed);
        assert!(home.place(1).is_some_and(|(_, loaded)| loaded) && home.place(0).is_none());
        home.forget_taken();
        lent.store(all, Ordering::Relaxed);
        assert_eq!(load(&mut home), 20);
        lent.store(16_384, Ordering::Relaxed);
        home.forget_taken();
        lent.store(all, Ordering::Relaxed);
        assert_eq!(load(&mut home), 45);
    }
}
