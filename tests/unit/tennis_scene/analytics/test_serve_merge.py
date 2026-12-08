from src.tennis_scene.analytics.identity.serve_merge import ServeView, merge_serve_views


def _view(clip: int, event: int, time: float, number: int, result: str) -> ServeView:
    return ServeView(
        {
            "clip_id": clip,
            "point_id": clip,
            "ball_event_id": event,
            "serve_number": number,
            "replay_index": 0,
            "result": result,
            "source_kind": "derived_annotation_score",
            "fault_cause": "net_fault" if result == "fault" else None,
            "evidence_json": {
                "evidence_ball_event_ids": [event],
                "result_reason": result,
            },
        },
        time,
        0.0,
        2.0,
        30.0,
    )


def test_overlapping_conflict_holds_the_disputed_attempt_and_later_number() -> None:
    first, successor = merge_serve_views(
        [
            _view(1, 5, 0.5, 1, "fault"),
            _view(2, 10, 0.51, 2, "let"),
            _view(1, 17, 1.2, 2, "in"),
        ]
    )[0]
    assert (first["serve_number"], first["result"]) == (None, "unknown")
    assert first["evidence_json"]["overlapping_conflicts"] == ["serve_number", "result"]
    assert first["evidence_json"]["evidence_ball_event_ids"] == [5, 10]
    assert (
        successor["serve_number"],
        successor["replay_index"],
        successor["result"],
    ) == (None, None, "in")
    assert (
        successor["evidence_json"]["number_reason"]
        == "conflicting_prior_serve_evidence"
    )
