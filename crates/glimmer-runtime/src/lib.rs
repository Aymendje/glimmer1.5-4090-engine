pub mod abl;
pub mod dflash;
pub mod engine;
pub mod external;
pub mod kv_cache;
pub mod office;
pub mod paged_kv;
#[cfg(test)]
mod test_files;
pub mod vision;
mod vision_home;
pub mod weights;
pub mod zero_entropy;

pub use abl::AblSwitch;
pub use dflash::{draft_depth, DFlash2Drafter, DraftTree, DraftTreeNode, DFLASH_RING_SLOTS, FAST_RING_SLOT, MAX_DFLASH_SLOTS};
pub use engine::{
    check_cutoffs, describe_row, init_rng_state, Apart, CacheCopy, CacheRows, CheckedDecision, DFlashStepOutcome, Decision, EngineOptions,
    Expected, FedRow, GenerationStats, GlimmerEngine, JsonChannelGuard, Pass, SampleParams, SamplingGuards, TokenLogprob,
    ToolCallChannelGuard, TopLogprobItem, Trace,
};
pub use glimmer_cuda::runtime::PinnedHostBuf;
pub use kv_cache::{snapshot_sections, HybridKvCache, SwaStorage};
pub use office::extract_office_document_text;
pub use paged_kv::{
    compute_page_hashes, compute_page_hashes_ex, MediaSpanIdentity, OffloadedBuf, PagedKvPool,
    MAX_SWA_SNAPSHOTS, PAGE_SIZE,
};
pub use vision::{
    compute_media_identity, decode_image, extract_and_transcribe_video_audio,
    extract_video_frames_cpu, hash_bytes_128, transcribe_audio_bytes, DecodedImage, EncodedMediaChunk,
    ExtractedVideoFrames, GlimmerVisionEncoder, MediaControl, PdfPageContent, PdfPageRaw, VISION_ENCODER_REV,
};
pub use weights::{ModelWeights, VisionEmbeddingMap};
pub use glimmer_cuda::runtime::rt_set_f16_sums;
