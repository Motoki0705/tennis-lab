"""Analytics-DB derived multi-view video QA generation, sampling, and scoring."""

from .generator import generate_db_qa_records, load_snapshot
from .sampler import SampledRecord, SamplingReport, sample_balanced_rounds
from .schema import (
    ALL_QUESTION_TYPES,
    RULE_VERSION,
    AnswerSpec,
    DbQaManifest,
    DbQaQuestionType,
    DbQaRecord,
    EvidenceRef,
    ProvenanceTier,
    VideoWindowSpec,
)
from .scoring import ScoredItem, score_answer, score_predictions
from .sft_bridge import (
    build_db_qa_messages,
    build_synthetic_video_payloads,
    build_video_payloads_from_camera_frames,
    decode_raw_video_payloads,
    format_assistant_answer,
)
from .video_design import (
    VIDEO_DESIGN_BY_QUESTION_TYPE,
    VideoInputDesign,
    build_video_window_spec,
    estimate_qwen35_video_tokens,
)

__all__ = [
    "ALL_QUESTION_TYPES",
    "AnswerSpec",
    "DbQaManifest",
    "DbQaQuestionType",
    "DbQaRecord",
    "EvidenceRef",
    "ProvenanceTier",
    "RULE_VERSION",
    "SampledRecord",
    "SamplingReport",
    "ScoredItem",
    "VIDEO_DESIGN_BY_QUESTION_TYPE",
    "VideoInputDesign",
    "VideoWindowSpec",
    "build_db_qa_messages",
    "build_synthetic_video_payloads",
    "build_video_payloads_from_camera_frames",
    "build_video_window_spec",
    "decode_raw_video_payloads",
    "estimate_qwen35_video_tokens",
    "format_assistant_answer",
    "generate_db_qa_records",
    "load_snapshot",
    "sample_balanced_rounds",
    "score_answer",
    "score_predictions",
]
