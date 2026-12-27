pub mod abl;
pub mod dflash;
pub mod engine;
pub mod kv_cache;
pub mod paged_kv;
pub mod vision;
pub mod weights;

pub use abl::AblSwitch;
pub use dflash::{DFlash2Drafter, DraftTree, DraftTreeNode, MAX_DFLASH_SLOTS};
pub use engine::{
    DFlashStepOutcome, EngineOptions, GenerationStats, GlimmerEngine, JsonChannelGuard,
    SampleParams, SamplingGuards, TokenLogprob, ToolCallChannelGuard, TopLogprobItem,
};
pub use kv_cache::{HybridKvCache, SwaStorage};
pub use paged_kv::{
    compute_page_hashes, compute_page_hashes_ex, MediaSpanIdentity, OffloadedBuf, PagedKvPool,
    PAGE_SIZE,
};
pub use vision::{
    compute_media_identity, extract_and_transcribe_video_audio, extract_office_document_text,
    hash_bytes_128, transcribe_audio_bytes, EncodedMediaChunk, GlimmerVisionEncoder,
    PdfPageContent, PdfPageRaw, VISION_ENCODER_REV,
};
pub use weights::{ModelWeights, VisionEmbeddingMap};
