pub mod attest;
pub mod cache;
pub mod calibrate;
pub mod cascade;
pub mod classifier;
pub mod climb;
pub mod climb_html;
pub mod compare_html;
pub mod conformal;
pub mod consensus;
pub mod dataset;
pub mod doctor;
pub mod eval;
pub mod experiment;
pub mod explain;
pub mod guide;
pub mod hierarchical;
pub mod ledger;
pub mod metrics;
pub mod model_calibration;
pub mod ood;
pub mod paired_eval;
pub mod primitives;
pub mod probe;
pub mod slicing;
pub mod stats;
pub mod synthesis;

pub use attest::{
    AttestationEngine, AttestationVerificationReport, DecisionReceipt, GuardAction,
    RECEIPT_VERSION, model_provenance_id, schema_digest,
};
pub use cache::{
    CacheFileSummary, CacheStats, DecisionCache, cache_dir, cache_summary, clear_cache,
    compute_schema_hash, fingerprint,
};
pub use calibrate::{
    BucketCalibrationReport, CalibratedAgentConfig, CalibrationLoss, CalibrationMetadata,
    CalibrationReport, CalibrationTuner, LabelBiasFit, parse_cost_weights,
};
pub use cascade::{
    CascadeConfig, CascadeDecision, CascadeRouter, DeferFit, DeferPoint, DeferPolicy, DeferSummary,
    RISK_GRID, SystemTier, binomial_lower_bound,
};
pub use classifier::{ClassifierConfig, LayaClassifier};
pub use conformal::{ConformalEngine, ConformalEval, ConformalProfile, ConformalReport, SetReport};
pub use consensus::{ConsensusEngine, ConsensusResult, ConsensusStatus, EnsembleFile, EnsembleFit};
pub use dataset::{
    CheckSeverity, DATASET_MANIFEST_VERSION, DatasetImporter, DatasetManifest, DatasetSplitter,
    DatasetVerifier, DatasetVerifyConfig, DatasetVerifyReport, DedupAction, DedupSummary,
    DeterministicRng, ImportConfig, ImportReport, ImportSource, LeakageOverlapReport, MinHashIndex,
    PreflightFinding, QuestionPreflightStats, SplitConfig, SplitFileMeta, SplitMix64, SplitOutput,
    SplitRatios, TRAINED_FILTER_MAGIC, TokenizerAuditStats, TrainedInputsFilter,
    compute_item_digest, compute_item_set_digest, compute_state_merkle_sha256, file_sha256_hex,
    normalize_state_for_leakage, normalize_template_for_grouping, parse_key_val_pairs,
    parse_value_map_specs, read_dataset_items, read_dataset_items_with, sha256_hex,
    sha256_u64_prefix, write_dataset_jsonl,
};
pub use eval::{
    Baseline, EvalEngine, EvalOptions, EvalReport, Evaluation, GateReport, Gates, Judged,
    Prediction, Predictions, QuestionJudge, check_gates, read_predictions, write_predictions,
};
pub use experiment::{
    ArenaDisagreement, ArenaSliceMatrix, ExperimentRunner, ModelArenaEntry, ModelArenaReport,
};
pub use explain::AttributionEngine;
pub use guide::{
    SAMPLE_FILES, WorkflowRecipe, build_workflow_recipes, print_workflow_guide, write_sample_files,
};
pub use hierarchical::{
    HierarchicalBenchResult, HierarchicalDecisionResult, HierarchicalRouter, HierarchicalStep,
    deciding_answers,
};
pub use metrics::{calculate_ece, has_label_sets, resolve_ground_truth_for_question};
pub use model_calibration::{
    MODEL_CALIBRATION_FILENAME, apply_persisted_calibration, calibrate_and_persist_checkpoints,
    calibration_path_for, load_checkpoint_calibration, load_checkpoint_calibration_from,
    load_model_calibration, save_checkpoint_calibration, save_checkpoint_calibration_at,
    save_model_calibration,
};
pub use ood::{OodDetector, OodEvaluation, OodProfile, compute_free_energy};
pub use paired_eval::{
    CalibrationMode, ExperimentParticipant, ExperimentVerdict, FlipKind, FlipTransition,
    LabelDeltaRow, McNemarStats, MetricDeltaCi, PairedComparisonSummary, PairedExperimentConfig,
    PairedExperimentReport, PairedExperimentRunner, PairedLatencyStats, PairedSliceRow,
    PrecomputedCalBundle, ProvenanceAuditReport, QuestionPairedReport, RegressionCase,
    SelectiveRiskSummary, holm_bonferroni, infer_base_checkpoint_from_artifact, inv_normal_cdf,
    mcnemar_test, normal_cdf, verify_experiment_provenance,
    verify_experiment_provenance_with_base_dir,
};
pub use probe::{
    BUNDLE_KIND, DEFAULT_TEACHER_WEIGHT, PROBE_KIND, Probe, ProbeBundle, ProbeFitOptions,
    RefreshOptions, RefreshReport, ValMetrics, choice_labels, fit_probe, fit_probe_bundle,
    fit_probe_with_spec, is_teacher_row, probe_labels, refresh, sample_weight,
};
pub use slicing::{
    ArenaSliceRow, SliceBy, SliceMetricEntry, evaluate_slices, evaluate_slices_with_results,
    extract_item_slice, print_arena_slice_matrix, print_slice_report,
};
pub use stats::{
    AccuracyStats, ConfusedPair, PerformanceStats, QuestionStats, SpeedStats, StatsEngine,
    SystemStatsReport, UncertaintyStats,
};
pub use synthesis::{
    InferredSchemaResult, SchemaKnapsackOptimizer, SchemaOptimizationResult, SchemaSynthesizer,
};
