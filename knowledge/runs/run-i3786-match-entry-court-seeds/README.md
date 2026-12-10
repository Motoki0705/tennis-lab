# 3クリップのコート候補収集

2026-12-08に `33522df18fed688e51cae4e6dd20cf3abc92b1ad` を実行した。共有training queue、`resource=all`。対象は `match_001` の `clip_000`、`clip_001`、`clip_033`。各4視点・1920×1080・60000/1001 fps。フレーム数は356・561・415で、全視点の切り出し境界を保存済みクリップと照合した。

`TENNIS_LAB_DINO_EXTENSION` に導入済みのCUDA拡張を指定した環境で次を実行した。

```bash
assets_root="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/third_party"
.venv/bin/python -m src.tennis_scene.match_pipeline \
  data/tennis_multiview/matches/match_001 \
  --output outputs/issue-3786/fixed/match_001 --players-per-side 2 \
  --export-fps 59.94005994005994 --external-assets "$assets_root" \
  --clip clip_000 --clip clip_001 --clip clip_033
```

| 段 | 結果 | 秒 |
| --- | --- | ---: |
| `match_inputs` | 元資料を別出力に複製 | 746.094 |
| `media/clip_000` | 4視点を書き出し | 72.916 |
| `media/clip_001` | 4視点を書き出し | 107.985 |
| `media/clip_033` | 4視点を書き出し | 79.044 |
| `court_seeds` | 各カメラ36件の候補を保存 | 260.049 |
| `shared_court` | 候補ファイルの参照解決で停止 | 1.810 |

候補ファイルのチェックサムは進捗台帳と一致した。行列のある候補はカメラ順に18、20、17、19件、単独検出で採用された候補は1、7、6、2件。元媒体とRGBのハッシュは、4カメラ×3クリップで試し、すべて一致した。

終了値は1。共有コートの当てはめを始める前に、役割ごとのパス規約が `.match_001-build/court/cam0.json` の先頭にある出力ルート名を拒否した。Codex呼び出しは0回だった。記録時点の出力は保管ディスク側に34.267 GB。 [段と照合の記録](observations.json)
