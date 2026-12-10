比較コマンドと使い方を追加し、main 向けの ready PR を作成しました。 [PR #4195](https://github.com/Motoki0705/tennis-lab/pull/4195)

- 最終 HEAD `1b07fc9f82c86356169afb9714755a3404236aa5` で合成テスト4件、pre-commit、push 前の規約テスト278件が通過しました。規約テストは、検証環境の依存不足と CLI の監査台帳への登録漏れを解消して再実行しました。
- 旧来と `gpt-6.1-sol` の3クリップ×4台で既報値を再現しました。`clip_002/cam3` は共通935フレームの30.3%が10画素超でした。比較表は `outputs/issue-4182/verified-two-source/report/comparison.json` にあります。
- `clip_002/cam3` の試験動画は全1,516フレーム、60000/1001 fps、H.264・yuv420p・先頭 `moov`、4.28 MiB でした。

4種類での動画12本と比較表は、#4181 の2モデルの入力を受領後に生成します。Artifact での再生確認はその後です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4195,"head":"1b07fc9f82c86356169afb9714755a3404236aa5","verification":[{"status":"passed","summary":"最終HEADで合成4件、pre-commit、push前の規約テスト278件が通過。規約テスト所要261.92秒"},{"status":"passed","summary":"旧来とgpt-6.1-solの3クリップ×4台の既報値を再現。clip_002 cam3の試験動画は全1516フレーム、60000/1001 fps、H.264、yuv420p、先頭moov、4484881バイト"},{"status":"not_run","summary":"4種類での12本生成とArtifact再生確認は#4181の入力受領後"}]}