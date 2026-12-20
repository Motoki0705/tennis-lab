from __future__ import annotations

from pathlib import Path
from typing import Literal

from src.tasks.annotation.contracts import (
    PredictionPreviewOperation,
)
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    write_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef, ClipManifest
from src.tasks.base.annotation.images.contracts import (
    Crop,
    ImageTile,
    PageView,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import save_plan
from src.tasks.base.annotation.predictions import PredictionContext
from src.tasks.player_detection.annotation.contracts import (
    Box as PlayerBox,
)
from src.tasks.player_detection.annotation.contracts import (
    PlayerFrameProposals,
    PlayerPredictions,
    PlayerProposal,
)
from src.tasks.player_detection.annotation.inference import (
    PlayerPredictionAdapter,
    observation_id,
)
from tests.support.tasks.annotation_predictions import Fixture, example
from tests.support.tasks.ball_detection.annotation import ProposalFixture


class PlayerFixture(PlayerPredictionAdapter):
    def __init__(self, count: int = 2) -> None:
        super().__init__()
        self.count = count

    def produce(
        self,
        layout: AnnotationLayout,
        context: PredictionContext,
        manifest: ClipManifest,
        directory: Path,
    ) -> ArtifactRef:
        return write_document(
            layout,
            directory / "boxes.json",
            PlayerPredictions(
                context_digest=context.sha256,
                rows=tuple(
                    PlayerFrameProposals(
                        frame_index=f.frame_index,
                        source_frame_index=f.source_frame_index,
                        source_pts=f.source_pts,
                        clip_pts=f.clip_pts,
                        observations=tuple(
                            PlayerProposal(
                                observation_id=observation_id(
                                    context, f.frame_index, rank
                                ),
                                candidate_index=rank,
                                confidence=0.8,
                                box=PlayerBox(x1=float(rank), y1=0.0, x2=64.0, y2=32.0),
                            )
                            for rank in range(
                                self.count if f.frame_index % 2 == 0 else 0
                            )
                        ),
                    )
                    for f in manifest.frames
                ),
            ),
        )


def prepared(
    tmp_path: Path,
    task: Literal["ball", "player"],
    *,
    count: int = 2,
) -> tuple[Fixture, ArtifactRef, ArtifactRef]:
    env = example(tmp_path, 32, task=task)
    prediction = env.service.run(
        env.reference, ProposalFixture() if task == "ball" else PlayerFixture(count)
    )
    plan = annotation_reference(env.layout, save_plan(env.layout, env.plan))
    return env, prediction, plan


def operation(
    prediction: ArtifactRef,
    task: Literal["ball", "player"],
    *,
    drawing: Literal["plain", "prediction"] = "prediction",
    frames: tuple[int, ...] = (0, 1),
    right: int = 64,
) -> PredictionPreviewOperation:
    return PredictionPreviewOperation(
        task=task,
        prediction=prediction,
        drawing=drawing,
        view=PageView(
            tiles=tuple(
                ImageTile(
                    frame_index=i, crop=Crop(left=0, top=0, right=right, bottom=32)
                )
                for i in frames
            ),
            columns=1,
            tile_width=128,
            tile_height=64,
            reason="initial model preview",
        ),
    )
