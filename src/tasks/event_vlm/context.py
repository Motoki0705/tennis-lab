"""Measure contact spacing and contextual landmarks in match annotations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from statistics import median
from typing import Any

from src.tasks.event_vlm.sources import MEIJI_FPS, MatchEventClip

SERVES = {"serve_overhead", "serve_underhand"}


def _distribution(frames: list[int]) -> dict[str, int | float]:
    ordered = sorted(frames)
    return {
        "n": len(ordered),
        "min": ordered[0],
        "p50": median(ordered),
        "p90": ordered[(len(ordered) - 1) * 90 // 100],
        "p95": ordered[(len(ordered) - 1) * 95 // 100],
        "max": ordered[-1],
    }


def context_report(clips: Sequence[MatchEventClip]) -> dict[str, object]:
    if not clips or any(clip.split != "train" for clip in clips):
        raise ValueError("Window selection context requires train clips")
    samples: dict[str, list[int]] = defaultdict(list)
    cases: list[dict[str, Any]] = []
    for clip in clips:
        rows = sorted(clip.evidence["events"], key=lambda e: (e["frame"], e["id"]))
        for previous, current in zip(rows, rows[1:], strict=False):
            samples["adjacent_events"].append(current["frame"] - previous["frame"])
        for index, event in enumerate(rows):
            frame = event["frame"]
            is_serve = event["subtype"] in SERVES
            if is_serve:
                samples["serve_context_available_before"].append(frame)
                later_contacts = (
                    r["frame"] - frame
                    for r in rows[index + 1 :]
                    if r["kind"] in {"net", "bounce"}
                )
                next_contact = min(later_contacts, default=None)
                if next_contact is not None:
                    samples["serve_to_next_net_or_bounce"].append(next_contact)
            checked = event.get("frame_window_checked")
            if checked is not None and (is_serve or event["kind"] == "net"):
                start, stop = checked
                if not 0 <= start <= frame <= stop < clip.frames:
                    raise ValueError(
                        f"Invalid review range for {clip.clip_id}/{event['id']}"
                    )
                name = "serve" if is_serve else "net"
                samples[f"{name}_checked_before"].append(frame - start)
                samples[f"{name}_checked_after"].append(stop - frame)
            if event["kind"] != "net":
                continue

            earlier_shots = [
                frame - e["frame"] for e in rows[:index] if e["kind"] == "shot"
            ]
            later_bounces = [
                (e["frame"], "adopted", e["id"])
                for e in rows[index + 1 :]
                if e["kind"] == "bounce" and e["frame"] > frame
            ]
            later_bounces += [
                (e["frame"], "excluded", e["id"])
                for e in clip.evidence["excluded_events"]
                if e["old_kind"] == "bounce" and e["frame"] > frame
            ]
            next_bounce = min(later_bounces, default=None)
            next_serve = next(
                (e for e in rows[index + 1 :] if e["subtype"] in SERVES), None
            )
            if earlier_shots:
                samples["previous_shot_to_net"].append(min(earlier_shots))
            if next_bounce is not None:
                samples["net_to_next_annotated_bounce"].append(next_bounce[0] - frame)
            if event["subtype"] == "service_let" and next_serve is not None:
                samples["let_to_next_serve"].append(next_serve["frame"] - frame)
            cases.append(
                {
                    "clip_id": clip.clip_id,
                    "event_id": event["id"],
                    "frame": frame,
                    "subtype": event["subtype"],
                    "checked": checked,
                    "frames_available_after": clip.frames - 1 - frame,
                    "next_bounce": next_bounce,
                    "next_serve_frame": None
                    if next_serve is None
                    else next_serve["frame"],
                }
            )
    return {
        "schema_version": "event_vlm.context_measurement.v1",
        "event_annotation_sha256": {clip.clip_id: clip.event_asset.sha256 for clip in clips},
        "split": "train",
        "clip_count": len(clips),
        "event_count": sum(len(clip.events) for clip in clips),
        "fps": MEIJI_FPS,
        "distributions_native_frames": {
            key: _distribution(values) for key, values in samples.items()
        },
        "net_cases": cases,
    }
