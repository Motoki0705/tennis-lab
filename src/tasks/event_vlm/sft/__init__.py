"""Versioned event VLM SFT assembly from frozen local inputs."""

from src.tasks.event_vlm.teacher.planning import PILOT_MANIFEST_SHA256

VERSION = "event-vlm-sft-v1"
V4_VERSION = "meiji-v4-short-windows-v2"
WEB_VERSION = "web-events-v1"
TEACHER_VERSION = "meiji-v4-teachers-v1/pilot"
INPUT_PINS = {
    V4_VERSION: PILOT_MANIFEST_SHA256,
    WEB_VERSION: "32480101efbd326691ec73221a6e62342407e72d8f3311c4f72f22529adf55ab",
    TEACHER_VERSION: "499db5885181260a488b9082e2656a9c109e5fc0c99be9db85e43e03107f2c3f",
}
