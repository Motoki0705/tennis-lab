"""Ball training entry points, actual updates and named-head faults."""

import pytest

from tests.integration.tasks.ball_detection.lifecycle_contracts import (
    exercise_mdd_resume,
)
from tests.integration.tasks.ball_detection.model_contracts import (
    CONFIG_DIR,
    FAMILIES,
    STANDALONE_MODELS,
    TEMPORAL_ARCHITECTURES,
)
from tests.support.model_contracts.exercise import exercise_family
from tests.support.model_contracts.faults import head_fault
from tests.support.model_contracts.lifecycle import (
    exercise_checkpoint,
    exercise_resume,
    omit_head,
    resume_fault,
)
from tests.support.model_contracts.registry import (
    assert_selector_coverage,
    configured_selectors,
)

pytestmark = pytest.mark.integration


def test_selector_coverage():
    trainable = {"conv_next_unet": "conv_next_unet", **{name: name for name in TEMPORAL_ARCHITECTURES}}
    assert_selector_coverage(configured_selectors(CONFIG_DIR), {**trainable, **STANDALONE_MODELS})
    assert set(FAMILIES) == set(trainable)


@pytest.mark.parametrize(
    "family",
    list(FAMILIES.values()),
    ids=lambda family: family.name,
)
def test_real_training_contract(tmp_path, family):
    exercise_family(family, tmp_path)


FAULTS = [
    (family, "model.final_conv" if name == "conv_next_unet" else "head")
    for name, family in FAMILIES.items()
]

@pytest.mark.parametrize(
    "family,path", FAULTS, ids=[family.name for family, _ in FAULTS]
)
@pytest.mark.parametrize("fault", ["detach", "optimizer"])
def test_head_fault_is_detected(tmp_path, family, path, fault):
    def inject(model):
        if path.startswith("model."):
            head_fault(path, fault)(model)
        elif fault == "detach":
            model.get_submodule(path).register_forward_hook(
                lambda _module, _args, output: output.detach()
            )
        else:
            model._contract_optimizer_exclusions = frozenset(
                id(p) for p in model.get_submodule(path).parameters()
            )

    expected = "missing gradients" if fault == "detach" else "optimizer missing"
    with pytest.raises(AssertionError, match=f"{expected}.*{path}"):
        exercise_family(family, tmp_path, mutate=inject)


@pytest.mark.parametrize(
    "family",
    list(FAMILIES.values()),
    ids=lambda family: family.name,
)
def test_checkpoint_all_public_outputs(tmp_path, family):
    exercise_checkpoint(family, tmp_path)


@pytest.mark.parametrize(
    "family,path", FAULTS, ids=[family.name for family, _ in FAULTS]
)
def test_checkpoint_missing_head_is_detected(tmp_path, family, path):
    def mutate(payload):
        omit_head(path)(payload.get("model_artifact", payload))

    with pytest.raises(RuntimeError, match="Missing key"):
        exercise_checkpoint(family, tmp_path, mutate=mutate)


def test_interrupted_training_matches_continuous(tmp_path):
    exercise_resume(FAMILIES["conv_next_unet"], tmp_path)


MDD_RESUME_FAMILIES = [FAMILIES[key] for key in TEMPORAL_ARCHITECTURES]

@pytest.mark.parametrize("family", MDD_RESUME_FAMILIES, ids=lambda family: family.name)
def test_mdd_interrupted_training_matches_continuous(tmp_path, family):
    exercise_mdd_resume(family, tmp_path)


@pytest.mark.parametrize("fault", ["optimizer", "rng", "data"])
def test_mdd_resume_fault_is_detected(tmp_path, fault):
    with pytest.raises(AssertionError, match="resume"):
        exercise_mdd_resume(FAMILIES["mdd_dpt_heatmap"], tmp_path, fault=fault)


@pytest.mark.parametrize("fault", ["optimizer", "rng", "data"])
def test_checkpoint_resume_state_omission_is_detected(tmp_path, fault):
    with pytest.raises(AssertionError, match="resume"):
        exercise_resume(
            FAMILIES["conv_next_unet"], tmp_path, mutate=resume_fault(fault)
        )
