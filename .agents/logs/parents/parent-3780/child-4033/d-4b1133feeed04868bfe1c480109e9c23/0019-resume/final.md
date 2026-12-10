実データは、人が終了原因3件を確認した後、`21e2b5a8b601af27a146942a4248ad8b45ab8dbd` の同じコマンドで再開できました。公開済みの目録を再利用し、882.330秒、終了値0で `statistics/reviewed_sequence/statistics.json` を生成しました。

| セルの状態 | 人のレビューあり | AIのみ | 差 |
|---|---:|---:|---:|
| `complete` | 297 | 95 | +202 |
| `partial` | 467 | 228 | +239 |
| `unavailable` | 2,476 | 2,809 | −333 |

`outcome-gt.json` に `human_reviewed` が3件記録され、統計では2件の終了原因にその来歴が付きました。残る1件は信頼度 `medium` のため保留です。全1,144件のチェックサムを照合し、公開側の変更は `SHA256SUMS` へのレビュー1行の反映だけでした。元の試合と再構成の作業コピーも照合しました。[再開コマンドと実行記録](https://github.com/Motoki0705/tennis-lab/blob/3fe9e7f1d62ce0e53682c1a984aba67cbad47d54/knowledge/runs/run-i4033-continuous-match/direct-run.md)

記録PRは再開の証拠を追記し、#4101 のマージを確認してノードを `000231` と `000232` に振り直しました。941ノードの検査と再現手順の参照検査はともに合格しました。[記録PR #4127](https://github.com/Motoki0705/tennis-lab/pull/4127)

実装PRの基底は `main` です。ローカルの `96146ed06e8388f3c3e789048edf0c54ccdd429c` で、版の変更後に公開済み試合から分析だけを再開する手順をREADMEに追記しました。pre-commit は合格し、対象56件は並列実行の55件と、15秒制限に達した1件の単独再実行で全件合格しました。専用PostgreSQLの回帰テストとpush前の規約テストを独立ジョブに登録しました。結果を受けてpushし、本文を更新してドラフトを解除します。[実装PR #4126](https://github.com/Motoki0705/tennis-lab/pull/4126)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261210T034621Z_ea9d742a120d_issue-4033-main-prepush"]},"pr":4126,"head":"21e2b5a8b601af27a146942a4248ad8b45ab8dbd","verification":[{"status":"passed","summary":"公開HEADで人のレビュー後に同じ実データコマンドを再開。終了値0、統計3,240セル、チェックサム1,144件を照合"},{"status":"passed","summary":"ローカルの96146ed06e8388f3c3e789048edf0c54ccdd429cでpre-commitと対象56件が合格。並列実行で時間切れの1件は単独再実行で合格"},{"status":"passed","summary":"記録PR #4127の3fe9e7f1d62ce0e53682c1a984aba67cbad47d54で941ノードと再現手順の参照を検証"},{"status":"not_run","summary":"専用PostgreSQLとpush前の規約テストは登録済みの独立ジョブで結果待ち"}]}