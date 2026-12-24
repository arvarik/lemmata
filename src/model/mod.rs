pub mod adapter;
pub mod bert;
pub mod checkpoint;
pub mod chunking;
pub mod direct;
pub mod downloader;
pub mod eurobert;
pub mod head_dispatch;
pub mod home;
pub mod hub;
pub mod meta_router;
pub mod native;
pub mod neobert;
pub mod registry;
pub mod remote;
pub mod safetensors;
pub mod schema;
pub mod worker;

pub use adapter::{
    AdapterConfig, MergeReport, ModelSpec, PeftBackend, TRAINING_MANIFEST_VERSION,
    TrainingManifest, detect_checkpoint_family, infer_base_checkpoint_from_adapter,
    is_base_encoder, merge_adapter_to_dir, sha256_file, validate_adapter_directory,
};
pub use checkpoint::{Checkpoint, DecisionModel};
pub use chunking::{ChunkStrategy, chunk_text_for_window, pool_window_logits};
pub use downloader::{Downloader, HfCli, HfRepo, VerificationReport};
pub use head_dispatch::{
    HeadParadigm, head_paradigm_for, render_nli_hypothesis, score_head_paradigm_adjustment,
};
pub use meta_router::{MetaRouteDecision, route_auto_best, summarize_route_distribution};
pub use registry::{
    DynamicModelSpec, compute_dir_size_bytes, inspect_model_directory, print_models_inventory,
    scan_registered_models,
};
pub use safetensors::{SafetensorsReport, inspect_safetensors, safetensors_header_sha256};
pub use schema::{
    DecisionAnswer, DecisionResult, Evidence, HierarchicalNode, HierarchicalSchema,
    HierarchicalValidationReport, Question, QuestionType, clean_email_body, estimate_tokens,
};
