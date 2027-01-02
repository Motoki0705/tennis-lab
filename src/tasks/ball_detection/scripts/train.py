"""Select a training family; each family owns its objective and restart policy."""

from src.utils.configuration.cli import dispatch_cli


def main() -> None:
    dispatch_cli("stage", {
        "convnext_heatmap": "src.tasks.ball_detection.training.convnext_heatmap.cli",
        "temporal": "src.tasks.ball_detection.training.temporal.cli",
        "vjepa": "src.tasks.ball_detection.vjepa.train_cli",
        "vjepa_fusion": "src.tasks.ball_detection.vjepa.fusion.train_cli",
    }, description="Ball detection training; choose an explicit learning stage.")


if __name__ == "__main__":
    main()
