"""The generation conditions agreed for RL readiness v1."""

from src.tasks.event_vlm.rl.rollout_generation import RolloutSampling

GENERATION_PROFILE_VERSION = "event_vlm.rl_readiness.generation.v1"
MODEL = "M2"
ENABLE_THINKING = True
GROUP_SIZE = 8
SAMPLES_PER_QUESTION = 64
DEFAULT_SEED = 0
MAX_LENGTH = 8192
MAX_NUM_SEQS = 256
MAX_NUM_BATCHED_TOKENS = 32768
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
