---
id: run-i4180-loopback-point-review
type: run
task: tennis_scene
sequence: 231
recorded_at: '2026-12-10'
title: 終了原因レビューから統計生成までのローカルHTTP検証
issue: 4180
provider: codex
date: '2026-12-10'
status: done
summary_impact: none
config:
  statistics_mode: reviewed_sequence
  review_port: 8905
  database_lifetime: cleanup
metrics:
  exit_code: 0
  clips: 3
  human_reviewed: 3
  human_corrected: 0
  snapshots: 3240
  complete_snapshots: 297
  partial_snapshots: 467
  unavailable_snapshots: 2476
  url_seconds: 84.94
  save_response_seconds: 2.20
  after_save_seconds: 296.88
repro:
  commit: cee9e0069a45e60d79ef3e91e5082a18b5f7cd2a
  command: '.venv/bin/python -m src.tennis_scene.analytics match-build run outputs/issue-4180/http-review/match_001 --output outputs/issue-4180/http-review/statistics-confirmed --database cleanup --strict --review-port 8905'
artifacts:
  log: outputs/issue-4180/http-review/pipeline-confirmed.log
  output_dir: outputs/issue-4180/http-review
parents: []
relations: []
papers: []
tags: []
---

# 3クリップのレビューと統計生成

#4033 の `continuous-3clips-direct-21e2b5a8b6/reconstruction/match_001` を作業用に複製した。
作業用のレビュー履歴を空にして、その SHA-256 を作業用目録に設定した。
人が 2026-12-10 に保存したレビューの3件を送信に使った。3件とも現在の判定の確認で、訂正は0件。

## 再現

1. 元の試合ディレクトリを保存先に `cp -a --reflink=auto` で複製する。複製側の
   `human_annotation/point_outcome_review.json` の `rounds` を空にした後、そのファイルの新しい
   SHA-256 を複製側の `SHA256SUMS` の該当行に設定する。元のレビューはHTTP送信の入力として使う。
2. Dockerを起動した環境で上記のコマンドを実行する。共有venvにDB依存が足りないこの検証環境では、
   `PYTHONPATH` に `../parent-3780-issue-4033-primary/outputs/issue-4033/pydeps` を設定した。
3. URLが表示されたら Windows 側から `GET /` で画面を表示する。検証ではWindowsの `curl.exe` で画面を取得し、
   続けて映像を範囲取得した。元のレビューJSONをブラウザと同じ
   `POST /review` のデータとして送信した。HTTPヘッダーは `Content-Type: application/json` と
   `Origin: http://localhost:8905` を指定した。
4. 対話で再現するときは、空のレビューを入れた `outputs/issue-4180/windows-review/match_001` を使う。
   上記コマンドの試合と出力を `outputs/issue-4180/windows-review/` 下の `match_001` と
   `statistics` に置き換える。URLをWindowsブラウザで開き、3件を順に「現在の判定を確認」して
   「レビューを保存」を押す。画面の保存確認に続き、端末に `"status": "complete"` が表示され、
   `statistics/reviewed_sequence/statistics.json` に統計が出る。Windowsブラウザでの手操作は人の最終確認項目。

## 観察

Windows側のGETと映像の範囲取得（HTTP 206）、3件のPOSTに成功した。
端末の表示は「ポイント終了原因のレビューを開いてください。 http://localhost:8905/」、
POSTの応答は「レビューを保存しました。端末に戻って進捗を確認してください。」だった。
起動からURL表示まで84.94秒、そこからHTTP保存の応答まで2.20秒、応答から統計完了まで296.88秒で、終了値は0だった。
先行試行ではWindows側の初回GETが接続エラーで終了した。完走した試行ではGETを間隔1秒で再試行できるようにした。

保存後のレビューは入力と一致し、最初にハードリンクしていた空のレビューは元の内容を保持した。
`manifest.json` とレビュー以外のチェックサムはすべて一致した。専用DBの掃除を完了した。

統計は `analytics_statistics.v19` の厳格読み。人が確認した終了原因は `net_error`、`out_long`、
`unreturned` が各1件。スナップショット3,240件は `complete` 297件、`partial` 467件、
`unavailable` 2,476件だった。

- 試合目録 SHA-256 `40b7c5c525150afdcd4a97f2c9cc321839c306b0d91065d66975ce113f6c21b9`
- 保存レビュー SHA-256 `05a36c957d4f504b2e917631e335e1448d41d192daec5b4beabb402ca47088af`
- `statistics.json` SHA-256 `89e506c865499fc0676fe85459303775c1202d61cc85fa57f018882f91a9845a`

合成試験を含む65件が35.24秒で合格し、実装コミットのpre-commitでruffとmypyが通過した。
今回確認したのは終了原因レビューの保存と統計生成の接続であり、モデルの精度・採用構成についての判断は現行の要約に従う。
[標準パイプラインの要約](../../summary.md#標準pipelinetennis_scene)
