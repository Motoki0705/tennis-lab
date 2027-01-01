"""検証セットの一覧（validation_set.json）を作る。映像と正解の元データを SHA-256 で固定する。"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SETUPS = {
    "S1": "ダブルス・強い日陰（match_001、4台）",
    "S2": "ダブルス・逆光と木の影（match_002・003、4台）",
    "S3": "シングルス・晴れ（match_004〜007、3台）",
    "S4": "1対2・夕方（match_008、3台。clip_000 は1対1）",
}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--imported", type=Path, required=True, help="match に入っていない球の注釈（import/<match>/<clip>.json）")
    parser.add_argument("--choice", type=Path, required=True, help="choose.py の出力")
    parser.add_argument("--size", type=int, default=8, help="条件ごとのクリップ数")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    choice = json.loads(args.choice.read_text())

    def entry(item: tuple[str, str, str]) -> dict[str, object]:
        setup, match, clip = item
        folder = args.matches / match / "clips" / clip
        record = json.loads((folder / "clip.json").read_text())
        cameras = record["camera_ids"]
        ball = args.matches / match / "ai_annotation/ball_positions" / f"{clip}.json"
        source = "match"
        if not ball.exists():
            ball, source = args.imported / match / f"{clip}.json", "import"
        media = {camera: sha256(folder / "media" / f"{camera}.mp4") for camera in cameras}
        if source == "import" and json.loads(ball.read_text())["media_sha256"] != media:
            raise ValueError(f"{match}/{clip}: the ball was annotated on other videos")
        return {"clip": f"{match}/{clip}", "setup": setup, "num_frames": record["num_frames"], "fps": record["fps"],
                "cameras": cameras, "media_sha256": media, "ball": {"source": source, "sha256": sha256(ball)}}  # fmt: skip

    items = [(setup, match, clip) for setup in SETUPS for match, clip, _ in choice[f"{setup}/{args.size}"]]
    with ThreadPoolExecutor(8) as pool:
        clips = sorted(pool.map(entry, items), key=lambda row: str(row["clip"]))
    args.output.write_text(json.dumps({"version": "meiji-2d-val-v1", "setups": SETUPS, "clips": clips}, ensure_ascii=False, indent=1) + "\n")
    print(len(clips), "clips", sum(len(row["cameras"]) for row in clips), "videos", sum(row["num_frames"] * len(row["cameras"]) for row in clips), "images")


if __name__ == "__main__":
    main()
