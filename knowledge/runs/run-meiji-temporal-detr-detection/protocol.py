"""Fixed inputs and evaluation choices for the Meiji temporal DETR comparison."""

from importlib import import_module
from pathlib import Path

from src.tennis_scene.evaluation.player_pose.detection_bootstrap import BootstrapPolicy
from src.tennis_scene.evaluation.player_pose.temporal_detection import TemporalPolicy

RUN_DIR = Path(__file__).resolve().parent
BASELINE_RUN = RUN_DIR.with_name("run-meiji-player-model-comparison")
BASELINE_MODULE = "knowledge.runs.run-meiji-player-model-comparison"
SPEED_BASELINE_MODULE = "knowledge.runs.run-person-model-speed-baseline"
EVALUATION_ID = "meiji_4cam/multiview-player-evaluation-v1"
EVALUATION_SHA256 = "3dc496513380a39d4511ff7f8711f4192eababa5109f6a0506f88a60baa70580"
SOURCE_ID = "meiji_4cam/multiview-v1"
SOURCE_SHA256 = "b9a33f87ac980c55ebc285c9a5a6f5edd657687be920aea2e14857c1ee845a45"
CAMERAS = ("cam0", "cam1", "cam2", "cam3")
CLIP_FRAMES = {"003": 369, "004": 586, "013": 469, "028": 1288, "040": 417, "057": 285}
FPS_NUMERATOR, FPS_DENOMINATOR = 60000, 1001
SIZE_WH = (1920, 1080)
EVALUATION_IMAGES, EVALUATION_BOXES = 6844, 26276
COMMON_SCORE = 0.50
TEMPORAL_POLICY = TemporalPolicy(
    max_sample_step=2,
    motion_cutoffs=(0.296, 1.179),
    edge_distance_px=10,
    overlap_iou=0.10,
    crossing_center_height_fraction=0.10,
    duplicate_iou=0.50,
    merged_coverage=0.70,
    merged_envelope_iou=0.50,
)
BOOTSTRAP_POLICY = BootstrapPolicy(draws=10_000, seed=2707, equivalence_margin_pp=1.0)
BASELINE_CONDITIONS = (
    ("dino-swin-l", "pt16"),
    ("dino-swin-l", "trt16"),
    ("rfdetr-l", "pt16"),
    ("rfdetr-l", "trt16"),
    ("ecdet-l-o365", "pt16"),
    ("ecdet-x-o365", "pt16"),
    ("rtdetrv4-l", "pt16"),
    ("rtdetrv4-x", "pt16"),
)

prediction_rows = import_module(f"{BASELINE_MODULE}.prediction_rows")
