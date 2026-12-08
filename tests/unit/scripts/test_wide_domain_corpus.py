from pathlib import Path

import pytest

from scripts.analysis import wide_domain_corpus
from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import EvaluationIndex


@pytest.mark.parametrize("old_key", ("manifest", "gt_dirs"))
def test_wide_population_rejects_mixed_evaluation_keys(old_key: str) -> None:
    with pytest.raises(ValueError, match=rf"Unexpected meiji evaluation keys.*{old_key}"):
        wide_domain_corpus._load_evaluation({
            "meiji": {
                "match_directory": "data/matches/match_001",
                "teacher_files": [],
                old_key: "obsolete",
            },
        })


def test_wide_population_loads_match_evaluation_and_pins_sft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    match_index = EvaluationIndex(frozenset(), frozenset(), (), {}, 2, 1)
    combined_index = EvaluationIndex(frozenset(), frozenset(), (), {}, 2, 1, 7)

    def load_match(path: Path, teachers: list[Path]) -> EvaluationIndex:
        assert path == tmp_path / "data/matches/match_001"
        assert teachers == [tmp_path / "data/teachers.jsonl"]
        return match_index

    def add_sft(
        index: EvaluationIndex, path: Path, *, manifest_sha256: str, checksums_sha256: str
    ) -> EvaluationIndex:
        assert index is match_index
        assert path == tmp_path / "data/sft/manifest.json"
        assert (manifest_sha256, checksums_sha256) == ("a" * 64, "b" * 64)
        return combined_index

    monkeypatch.setattr(wide_domain_corpus, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(wide_domain_corpus, "load_meiji_evaluation", load_match)
    monkeypatch.setattr(wide_domain_corpus, "with_sft_evaluation", add_sft)

    assert wide_domain_corpus._load_evaluation({
        "meiji": {
            "match_directory": "data/matches/match_001",
            "teacher_files": ["data/teachers.jsonl"],
        },
        "known_sft_evaluation": {
            "manifest": "data/sft/manifest.json",
            "manifest_sha256": "a" * 64,
            "sha256sums_sha256": "b" * 64,
        },
    }) is combined_index
