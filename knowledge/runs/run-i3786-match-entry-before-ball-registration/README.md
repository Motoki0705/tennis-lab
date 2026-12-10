# 元動画からの再構成とボール2D登録

実行日は2026-12-09。対象のHEADは `906d7cd1b83a6313aeee9d83005fb5b1a23a8f96`。共有training queueの `0-8203225403173771632_2026-12-09T00-03-16-826228367Z_55857_i3786-match001-end-to-end.job` で実行した。

参照試合は目録のSHA-256 `d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d` で照合した。対象の `clip_000`、`clip_001`、`clip_033` は各4カメラ・1920×1080・60000/1001 fps、356・561・415フレーム。既存のCUDA拡張を `TENNIS_LAB_DINO_EXTENSION` に指定して実行した。

```bash
assets_root="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/third_party"
.venv/bin/python -m src.tennis_scene.match_pipeline \
  data/tennis_multiview/matches/match_001 \
  --output outputs/issue-3786/complete/match_001 --players-per-side 2 \
  --export-fps 59.94005994005994 --external-assets "$assets_root" \
  --clip clip_000 --clip clip_001 --clip clip_033
```

| 段 | 結果 | 秒 |
| --- | --- | ---: |
| `match_inputs` | 元資料を複製 | 635.604 |
| `media/clip_000` | 4視点を書き出し | 67.228 |
| `media/clip_001` | 4視点を書き出し | 100.882 |
| `media/clip_033` | 4視点を書き出し | 72.553 |
| `court_seeds` | 4カメラの候補を作成 | 228.150 |
| `shared_court` | 正常6組・警告6組・使用停止0組 | 149.669 |
| `observations` | 3クリップの人物・コートなどの観測 | 1933.073 |
| `court_side` | 試合共通の向きを決定 | 0.727 |
| `tracking/clip_000` | 3D候補と追跡を作成 | 9.845 |
| `tracking/clip_001` | 3D候補と追跡を作成 | 13.928 |
| `tracking/clip_033` | 3D候補と追跡を作成 | 9.861 |
| `upstream_scenes` | 3クリップの元シーンと身体を組み立て | 288.003 |
| `ball_2d/clip_000` | `VideoAnnotationInput.frames` の検証で停止 | 1.361 |

終了値は1、Codex呼び出しは0回。進捗台帳から、作業用シーンと媒体の生成を確認した。記録時点の作業出力は37.591 GBで、保管ディスク上に残した。 [進捗と停止理由](observations.json)
