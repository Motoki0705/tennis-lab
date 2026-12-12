"""Versioned generation conditions for RL readiness."""

from dataclasses import dataclass, replace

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
A1_CAMERA_SEED = 3696
A1_MIN_CAMERAS = 2
A1_MAX_CAMERAS = 4


@dataclass(frozen=True)
class GenerationProfile:
    sampling: RolloutSampling
    max_length: int


GENERATION_PROFILES = {
    GENERATION_PROFILE_V1: GenerationProfile(SAMPLING, MAX_LENGTH),
    GENERATION_PROFILE_V2: GenerationProfile(
        replace(SAMPLING, max_tokens=5120), max_length=11920
    ),
}


def get_generation_profile(version: str) -> GenerationProfile:
    if version not in GENERATION_PROFILES:
        raise ValueError(f"Unsupported generation profile: {version}")
    return GENERATION_PROFILES[version]


def require_thinking_profile(request: RunRequest) -> None:
    profile = get_generation_profile(request.generation_profile)
    extra = request.model_extra or {}
    if extra.get("enable_thinking", True) is not True:
        raise ValueError("The RL readiness generation profiles require thinking mode")
    if request.generation_profile == GENERATION_PROFILE_V2:
        sampling = extra.get("sampling")
        engine = extra.get("engine")
        if (
            not isinstance(sampling, dict)
            or sampling.get("max_tokens") != profile.sampling.max_tokens
            or not isinstance(engine, dict)
            or engine.get("max_model_len") != profile.max_length
        ):
            raise ValueError("Saved token limits differ from the v2 generation profile")
