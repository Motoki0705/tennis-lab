"""The generation conditions agreed for RL readiness v1."""

from src.tasks.event_vlm.rl.rollout_generation import RolloutSampling

from .records import DEFAULT_N_SAMPLES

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
