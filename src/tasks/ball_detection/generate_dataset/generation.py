"""Validate one source and generate or extend its independent dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from omegaconf import DictConfig
from pydantic import Field, TypeAdapter

from src.tasks.ball_detection.data.datasets.contracts import SPLITS, Split
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from src.tasks.base.annotation.contracts import Document, PositiveInt
from src.tasks.base.configuration import (
    as_config_mapping,
    exact_config_mapping,
    require_config_mapping,
)
from src.utils.configuration import (
    PathResolver,
    PathRole,
    RuntimePathRoots,
    SemanticConfigurationError,
)
from src.utils.paths import PROJECT_ROOT

from .sources.external import ExternalConfig, write_external


class TrackNet(Document):
    dataset: Literal["tracknet"]
    root: str
    fps: PositiveInt
    split: dict[Split, list[str]]

    def groups(self) -> dict[str, Split]:
        if set(self.split) != set(SPLITS) or not self.split["train"]:
            raise ValueError(
                "TrackNet needs train, val and test splits with at least one train game"
            )
        groups: dict[str, Split] = {}
        for split in SPLITS:
            for game in self.split[split]:
                if not game or game in groups:
                    raise ValueError("Games must be nonempty and assigned once")
                groups[game] = split
        return groups


class Meiji(Document):
    dataset: Literal["meiji"]
    root: str
    workers: PositiveInt


class Web(Document):
    dataset: Literal["web"]
    request: str
    input: Literal["review", "video"]


Source = Annotated[
    TrackNet | Meiji | Web | ExternalConfig, Field(discriminator="dataset")
]


@dataclass(frozen=True)
class Generation:
    source: Source
    path: Path
    destination: Path

    @classmethod
    def from_config(cls, config: DictConfig) -> Generation:
        raw = exact_config_mapping(
            as_config_mapping(config, path="configuration"),
            path="configuration",
            required_keys={"paths", "source"},
            optional_keys={"hydra"},
        )
        paths = PathResolver(
            RuntimePathRoots.from_mapping(
                require_config_mapping(raw, "paths", path="configuration"),
                repository_root=PROJECT_ROOT,
            )
        )
        try:
            source = TypeAdapter(Source).validate_python(raw["source"])
            if isinstance(source, TrackNet):
                source.groups()
        except ValueError as error:
            raise SemanticConfigurationError(f"Invalid ball source: {error}") from error
        path = (
            paths.resolve(PathRole.ARTIFACT, source.request)
            if isinstance(source, Web)
            else paths.resolve(PathRole.DATA, source.root)
        )
        destination = paths.validate(
            PathRole.DATA,
            paths.roots.data_root / "ball_detection" / source.dataset,
        )
        if path.is_relative_to(destination) or destination.is_relative_to(path):
            raise SemanticConfigurationError("Dataset and input must be separate")
        return cls(source, path, destination)

    def build(self) -> BallDataset:
        source = self.source
        if isinstance(source, Web):
            from src.tasks.ball_detection.generate_dataset.publishing.contracts import (
                PublishRequest,
                VideoPublishRequest,
            )
            from src.tasks.ball_detection.generate_dataset.publishing.publisher import (
                BallPublisher,
                web_root,
            )
            from src.tasks.base.annotation.paths import AnnotationLayout

            layout = AnnotationLayout.production()
            if self.destination.resolve() != web_root(
                layout
            ).resolve() or not self.path.resolve().is_relative_to(layout.root):
                raise ValueError(
                    "Web publication requires the registered campaign and its Web root"
                )
            payload = self.path.read_bytes()
            if source.input == "review":
                from src.tasks.annotation.reviews import validate_closed
                from src.tasks.base.annotation.artifacts import verify_reference
                from src.tasks.base.annotation.plan import load_plan

                review = PublishRequest.model_validate_json(payload)
                plan = load_plan(verify_reference(layout, review.plan))
                if review.adoptions != validate_closed(layout, plan, review.plan):
                    raise ValueError(
                        "Publication must include all registered adoptions"
                    )
                BallPublisher(layout).publish(review)
            else:
                BallPublisher(layout).publish(
                    VideoPublishRequest.model_validate_json(payload)
                )
            return BallDataset(self.destination, "web")

        with dataset_writer(self.destination, source.dataset) as writer:
            if isinstance(source, TrackNet):
                from .sources.release import write_release

                digest = writer.publish(
                    write_release(writer, self.path, source.fps, source.groups())
                )
            elif isinstance(source, Meiji):
                from .sources.recording import MatchInputs, write_match

                records, _ = write_match(
                    MatchInputs(self.path), writer, workers=source.workers
                )
                digest = writer.publish(records)
            else:
                digest = writer.publish(write_external(writer, source, self.path))
        return BallDataset(self.destination, source.dataset, expected_digest=digest)


def validate_generate_boundary(config: DictConfig) -> None:
    Generation.from_config(config)
