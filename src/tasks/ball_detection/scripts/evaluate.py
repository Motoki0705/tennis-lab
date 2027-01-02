"""Evaluate a saved model or compare declared evaluation jobs."""

from src.utils.configuration.cli import dispatch_cli


def main() -> None:
    dispatch_cli("mode", {
        "heatmap": "src.tasks.ball_detection.evaluation.heatmap_cli",
        "vjepa": "src.tasks.ball_detection.vjepa.predict_cli",
        "vjepa_fusion": "src.tasks.ball_detection.vjepa.fusion.predict_cli",
        "manifest": "src.tasks.ball_detection.evaluation.manifest_cli",
        "temporal": "src.tasks.ball_detection.evaluation.temporal_cli",
        "top_point": "src.tasks.ball_detection.evaluation.top_point.cli",
    }, description="Ball detection evaluation; checkpoint contracts remain explicit.")


if __name__ == "__main__":
    main()
