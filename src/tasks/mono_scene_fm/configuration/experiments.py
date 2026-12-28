"""Expand the shared, versioned experiment matrix into strict checkpoint configs."""

import json
import re
from pathlib import Path

from src.tennis_scene.analytics.ingest.input_files import json_object

from ..ball.store import BALL_VERSIONS
from .flow import FeatureSpec, FlowConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# E033 separates the teacher from two changes of the recipe. Both seeds of each run
# are e029-vjepa-comb with these settings and nothing else.
OLD, NEW = "m001-common-old-v1", "m001-common-new-v1"
E033: dict[str, dict[str, object]] = {
    "e033-apair": dict(teacher_version=OLD),
    "e033-b": dict(teacher_version=NEW),
    "e033-m": dict(teacher_version=NEW, detection_dropout=0.15),
    "e033-s": dict(teacher_version=NEW, tau="zero_logit_mix"),
    "e033-ms": dict(teacher_version=NEW, detection_dropout=0.15, tau="zero_logit_mix"),
}


# E034 trains two recipes of E033 on all matches. Its runs share their other data, their
# number of updates and the interval of their checkpoints. Nothing else is new.
ALLMATCH = "allmatch-fm-v1"
E034 = {"e034-allmatch-b": "e033-b", "e034-allmatch-c": "e033-ms"}


def check_e034(configs: dict[str, FlowConfig]) -> None:
    runs = {name: cfg for name, cfg in configs.items() if cfg.allmatch_version}
    expected = {name + suffix for name in E034 for suffix in ("", "-43")}
    if not runs and not any(name.startswith("e034") for name in configs):
        return
    if runs.keys() != expected or expected != {n for n in configs if "allmatch" in n}:
        raise ValueError("All matches train only the listed E034 runs")
    if len({(cfg.updates, cfg.checkpoint_every) for cfg in runs.values()}) != 1:
        raise ValueError("The runs of E034 share one number of updates and interval")
    for name, cfg in runs.items():
        stem = name.removesuffix("-43")
        change = dict(
            teacher_version=None,
            allmatch_version=ALLMATCH,
            updates=cfg.updates,
            checkpoint_every=cfg.checkpoint_every,
        )
        if cfg != configs[E034[stem] + name.removeprefix(stem)].model_copy(
            update=change
        ):
            raise ValueError(f"{name} must be {E034[stem]} on all matches")


def check_e033(configs: dict[str, FlowConfig]) -> None:
    for name, cfg in configs.items():
        change = E033.get(name.removesuffix("-43"))
        if change is None:
            if name.removesuffix("-43") in E034:
                continue  # check_e034 compares it with its E033 run.
            if (
                name.startswith("e033")
                or cfg.teacher_version is not None
                or cfg.tau == "zero_logit_mix"
            ):
                raise ValueError("Only the listed E033 runs set these teachers or tau")
            continue
        seed = 43 if name.endswith("-43") else 42
        base = configs["e029-vjepa-comb"].model_dump()
        if cfg.model_dump() != base | change | dict(seed=seed):
            raise ValueError(f"{name} must be e029-vjepa-comb with {change}")


def experiments(path: Path = CONFIGS / "experiments.json") -> dict[str, FlowConfig]:
    doc = json_object(path.read_bytes(), "experiments")
    if doc.keys() != {"common", "sources", "recipes", "runs", "sizes"}:
        raise ValueError("Unknown experiment sections")
    sources = {
        key: FeatureSpec.model_validate_json(json.dumps(v))
        for key, v in doc["sources"].items()
    }
    result = {}
    for name, row in doc["runs"].items():
        recipe, keys, seed, *options = row
        if len(options) > 1:
            raise ValueError("Expected one optional run settings object")
        overrides = dict(options[0]) if options else {}
        size = overrides.pop("size", None)
        if overrides.keys() - {
            "pack_2x2",
            "temporal_weight",
            "noise_sigma_frames",
            "skeleton",
            "feedback_limit",
            "visual",
            "ball_visual",
            "ball_2d",
            "ball_feedback",
            "ball_ray",
            "ball_ray_origin",
            "ball_version",
            "fm_target",
            "video_dropout",
            "detection_dropout",
            "contact",
            "reread",
            "fk_weight",
            "train_clips",
            "web_version",
            "meiji_version",
            "meiji_mix",
            "teacher_version",
            "allmatch_version",
            "floor_weight",
            "updates",
            "checkpoint_every",
        }:
            raise ValueError("Unknown run settings")
        if "train_clips" in overrides:
            if not isinstance(overrides["train_clips"], list):
                raise ValueError("Expected an explicit list of training clips")
            overrides["train_clips"] = tuple(overrides["train_clips"])
        if "meiji_mix" in overrides:
            overrides["meiji_mix"] = tuple(overrides["meiji_mix"])
        if "ball_visual" in overrides and not keys:
            raise ValueError("Omit ball_visual when visual is disabled")
        # Web mixtures keep the 30,000 match updates and add the Web ones on top.
        general = name.startswith("e030-vjepa-general")
        floor = general or name.startswith("e029-vjepa-comb-web")
        web = floor or name == "e026-vjepa-web"
        meiji = "meiji" in name  # the name says which data a checkpoint has seen
        allmatch = "allmatch" in name
        if (
            web != ("web_version" in overrides)
            or meiji != ("meiji_version" in overrides)
            or allmatch != ("allmatch_version" in overrides)
            or (web or meiji or allmatch) != ("updates" in overrides)
            or allmatch != ("checkpoint_every" in overrides)
        ):
            raise ValueError("Unexpected Web, Meiji or other matches, or updates")
        if floor != ("floor_weight" in overrides):
            raise ValueError("Only E029 and E030 Web mixtures must penalize the floor")
        stem = name.removesuffix("-43")
        hides = general or "detection_dropout" in E033.get(E034.get(stem, stem), {})
        if hides != ("detection_dropout" in overrides):
            raise ValueError(
                "Only E030 general, E033 m and ms and E034 c must hide detections"
            )
        dimensions = doc["sizes"][size] if size is not None else {}
        if size is not None and dimensions.keys() != {"width", "heads", "layers"}:
            raise ValueError("Only model dimensions can change with size")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or bool(
            keys
        ) != overrides.get("visual", True):
            raise ValueError("Invalid experiment name or visual feature settings")
        result[name] = FlowConfig(
            **(doc["common"] | dimensions | overrides),
            **doc["recipes"][recipe],
            features=tuple(sources[key] for key in keys),
            seed=seed,
        )
        if (result[name].train_clips is not None) != (name == "e019-vjepa-half"):
            raise ValueError("Only E019 must select the half training split")
        rays = ("e027-", "e029-", "e030-", "e031-", "e033-", "e034-")
        if result[name].ball_ray != name.startswith(rays):
            raise ValueError(
                "Only E027, E029 to E031, E033 and E034 must enable ball rays"
            )
        if (result[name].ball_ray_origin == "closest") != name.startswith("e030-"):
            raise ValueError("Only E030 must use the closest point of the ray")
        if result[name].ball_version != BALL_VERSIONS.get(name):
            raise ValueError("Unexpected ball_version for experiment")
    check_e033(result)
    check_e034(result)
    return result
