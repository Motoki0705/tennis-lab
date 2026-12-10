# 先頭3クリップの動画から統計までの通し検証

固定校正と多視点追跡を使った実行は3クリップの公開と終了原因レビュー待ちまで進んだ。人が保存したレビューを使って同じコマンドを再開し、統計3,240セルを生成した。 [通し実行と再開の結果](direct-run.md)

2026-12-10 JST、実装 `42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56` で元動画から1回実行した。対象は `match_001` の `clip_000`、`clip_001`、`clip_002`。元の4視点と人手入力を使い、出力は新しいディレクトリに分けた。人手スコアは `clip_000` の試合開始を起点に 0–0 → 1–0 → 1–1 → 1–2 と連続している。 [範囲と費用の計画](https://github.com/Motoki0705/tennis-lab/issues/3781#issuecomment-7560609340)

## 終了位置と根拠

共有GPUキューに1件登録し、5,108.537秒で終了値1だった。 `upstream_scenes` の `clip_002` のカメラ間選手対応が停止した。エラーは `ReconstructionUnavailable` の `Identity 1 (990 frames) is too close to player identity 4 (1514 frames)`。

この判定は、同じコート半面の候補を出現フレーム数で並べた時の、採用境界と次点を照合する。990 ÷ 1,514 = 65.39% は上限50%を超えるため、候補の採否を確定できなかった。 `clip_002` の1,516フレームはメディア生成・観測・3D候補と追跡まで完了した。 [選手対応の判定](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tasks/player_association/association/associate.py#L265-L283)

| 段 | 所要秒 | 結果 |
|---|---:|---|
| 試合入力 | 644.245 | 完了 |
| 区間の同期書き出し `clip_000`、`clip_001`、`clip_002` | 63.865 / 97.276 / 256.173 | 完了 |
| コート初期推定・共有コート | 235.898 / 153.547 | 完了 |
| 人物・球の観測 | 3,173.399 | 完了 |
| コート向き | 0.613 | 完了 |
| 3D候補・追跡 `clip_000`、`clip_001`、`clip_002` | 9.740 / 14.180 / 35.409 | 完了 |
| 上流シーンの生成 | 92.595 | `clip_002` の選手対応で停止 |

全3クリップのCodex試行・利用量は0で、ログを作る段に到達していない。新しいボール・イベント・終了原因・サーブ試行・勝者と既存注釈との比較には、上流シーンを完成させた実行が必要。公開目録と統計出力先は生成前の状態で、終了原因のレビュー画面、レビュー待ちからの再開、明示したAIモードのセル比較は公開目録の生成後に行う。

## 保管と再現

`outputs/issue-4033/continuous-3clips-42a9d4e/reconstruction/.match_001-build/` に作業を保持した。11段の受領記録にある940ファイルが揃い、同期メディア・共有コート・3D候補と追跡・コピーした入力メタデータの166ファイルで受領記録のSHA-256と一致した。元メディア6ファイルと観測768ファイルは所在を照合した。元の目録、チェックサム一覧、人手入力の7ファイルは登録時に固定したSHA-256と一致した。実行ログと進捗のSHA-256は、段ごとの受領記録とともに保存した。 [実行の証拠](evidence.json)

実行コマンドを以下に示す。`RUN` は空の保管ディスク上の出力先、`ASSETS_ROOT` は固定モデル実装のディレクトリ。前段の実データ検証と同じDINO CUDA拡張を `TENNIS_LAB_DINO_EXTENSION` に指定した。元データの人手入力は読み取り専用で参照した。

```bash
TENNIS_MATCH_STAGE_TIMEOUT_SECONDS=14400 \
  .venv/bin/python -m src.tennis_scene.match_pipeline \
  data/tennis_multiview/matches/match_001 \
  --output "$RUN/reconstruction/match_001" --players-per-side 2 \
  --annotation-parallel 3 --export-fps 59.94005994005994 --external-assets "$ASSETS_ROOT" \
  --clip clip_000 --clip clip_001 --clip clip_002 \
  --statistics-output "$RUN/statistics" --statistics-database cleanup --strict
```

GPU・再構成の実行はこの1回。通し検証の続行は選手対応の扱いと条件の判断後とする。

保存済み配列をCPUで照合し、追跡片の分裂、既存試合でも起きていた同じ停止、最終出力の依存を確認した。 [選手対応の診断](association-diagnosis.md)
