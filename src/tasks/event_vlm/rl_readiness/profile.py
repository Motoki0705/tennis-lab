"""Versioned generation conditions for RL readiness."""

from dataclasses import replace

from src.tasks.event_vlm.rl.rollout_generation import RolloutSampling

from .records import (
    DEFAULT_N_SAMPLES,
    GENERATION_PROFILE_V1,
    GENERATION_PROFILE_V2,
    RunRequest,
)

MODEL = "M2"
ENABLE_THINKING = True
DEFAULT_SEED = 0
MAX_LENGTH = 8192
MAX_NUM_SEQS = 256
MAX_NUM_BATCHED_TOKENS = 32768
MAX_QUESTION_BATCH_SIZE = MAX_NUM_SEQS // DEFAULT_N_SAMPLES
DEFAULT_QUESTION_BATCH_SIZE = 2
SAMPLING = RolloutSampling(
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    repetition_penalty=1.0,
    max_tokens=1024,
)
SAMPLING_PROFILES = {
    GENERATION_PROFILE_V1: SAMPLING,
    GENERATION_PROFILE_V2: replace(SAMPLING, max_tokens=5120),
}
A1_CAMERA_SEED = 3696
A1_MIN_CAMERAS = 2
A1_MAX_CAMERAS = 4


def generation_sampling(version: str) -> RolloutSampling:
    if version not in SAMPLING_PROFILES:
        raise ValueError(f"Unsupported generation profile: {version}")
    return SAMPLING_PROFILES[version]


def require_thinking_profile(request: RunRequest) -> None:
    generation_sampling(request.generation_profile)
    if (request.model_extra or {}).get("enable_thinking", True) is not True:
        raise ValueError("The RL readiness generation profiles require thinking mode")
