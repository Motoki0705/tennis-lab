# 試合入口の初回実行

実行日は2026-12-08、コードは `47ea97534d2ac099f174eb6cc90a7a1951aa604e`。共有training queueで `resource=all` を使用した。対象は `match_001` の `clip_000`（356フレーム）と `clip_001`（561フレーム）、各4視点・1920×1080・60000/1001 fps。映像の切り出し計画を既存クリップの全視点の元フレーム境界と照合した。

`TENNIS_LAB_DINO_EXTENSION` に導入済みのCUDA拡張を指定した環境で次を実行した。

```bash
assets_root="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/third_party"
.venv/bin/python -m src.tennis_scene.match_pipeline \
  data/tennis_multiview/matches/match_001 \
  --output outputs/issue-3786/real/match_001 --players-per-side 2 \
  --export-fps 59.94005994005994 --external-assets "$assets_root" \
  --clip clip_000 --clip clip_001
```

| 段 | 結果 | 秒 |
| --- | --- | ---: |
| `match_inputs` | 元資料を別出力に複製 | 661.656 |
| `media/clip_000` | 4視点を書き出し | 70.259 |
| `media/clip_001` | 4視点を書き出し | 107.017 |
| `court_seeds` | `CourtRegionUnavailable` で停止 | 69.456 |

終了値は1。進捗台帳とキューの結果を照合した。記録時点の出力は保管ディスク側に34.240 GB。後続の再構成とCodexの注釈は開始前だった。 [段の記録](observations.json)
