from dataclasses import replace

from tests.support.tasks.ball_detection.temporal import small_model


def stage_config(*, kinds=("ib",) * 5, expansion=2.0):
    from dataclasses import asdict

    from src.tasks.ball_detection.models.mdd.stage_config import MDDStageHeatmapConfig

    return MDDStageHeatmapConfig(
        **asdict(replace(small_model("dpt"), encoder_variant="x3d_csn", temporal_mixing="depthwise3d",
                         residual_blocks=(0, 1, 2, 3, 3, 2))),
        stage_blocks=kinds, expansion_ratios=(expansion,) * 5,
    )
