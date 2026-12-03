"""Check that the synthetic adapter emits a complete recording receipt."""

import json
from types import SimpleNamespace

from host import clock_totals, execute

from src.tennis_scene.pipeline.runtime.batching import (
    BatchAddress,
    BatchSource,
    BatchUnit,
    SourceMemory,
    WorkingMemory,
)
from src.utils.inference_recording import InferenceRecorder


def test_replay_batches_can_be_saved_with_actual_items_and_capacity(tmp_path):
    def units():
        for frame, camera in enumerate(("cam0", "cam1", "cam1")):
            yield BatchUnit(BatchAddress("clip", camera, frame), "shape", frame, 1)

    written = []
    adapter = SimpleNamespace(
        batch_model="hmr2",
        open_batch=lambda *_: BatchSource(
            units(),
            lambda unit, value: written.append((unit.payload, value)),
            lambda: written,
        ),
        infer_batch=lambda batch, _: [unit.payload * 2 for unit in batch],
    )
    output = tmp_path / "recording.json"
    with InferenceRecorder(output, synchronize_cuda=False) as recorder:
        replayed, counts = execute(
            adapter,
            None,
            "clip",
            None,
            2,
            SourceMemory(WorkingMemory(8)),
        )

    receipt = json.loads(output.read_text())
    dispatch = receipt["batch_dispatches"]["hmr2"]
    assert receipt["status"] == "complete"
    assert (dispatch["batches"], dispatch["items"], dispatch["total_capacity"]) == (
        2,
        3,
        4,
    )
    assert dispatch["cross_source_batches"] == 1
    assert dispatch["cross_clip_batches"] == 0
    assert counts == {2: 1, 1: 1}
    assert replayed == [(0, 0), (1, 2), (2, 4)]
    assert clock_totals(recorder.events)["batch_dispatch/model_call"]["count"] == 2
