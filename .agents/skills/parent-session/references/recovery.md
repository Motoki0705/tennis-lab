# 停止・応答喪失からの復旧

再開時は元のrepo・親番号・stateを使う。GitHubのIssue/PRとローカルの保存は別々に進む。途中失敗なら、どこまで適用されたかを読み、不足した操作から再開する。

| 症状 | 最初に照合するもの | 再開条件と操作 |
|---|---|---|
| 登録・引継ぎ後の表示エラー | `status` の担当と、失敗した操作の応答 `parent_action_applied` | 担当が適用済みなら `display_sync.repair` で表示だけを修復する。 |
| 登録・引継ぎ後の証拠エラー | 応答の `parent_action_applied` と `assignment_evidence` | `assignment_evidence.retry` に従い、担当を保存したセッションで `register` または同じ `--note-file` の `handoff --accept` を再実行する。送信結果が不明な場合は証拠Issueとjournalを照合する。 |
| `creation uncertain`、通知の応答喪失 | 親番号・repo、証拠Issueのbinding、通知keyと保存済みspec | `evidence` とGitHubで既存記録を照合する。同一通知が `pending` なら同じspecで続行。送信済みで対象を確認できない場合はjournalを保全し、重複POSTを防ぐ。 |
| 手動ワーカーの結果が返らない | `status` の担当名・委任IDと `tl worker-status` のrun | `receive-worker` の124は待機時間満了。同じ指定で待ち直せる。終了記録が見つからない場合は `worker-diagnostics` でrunnerと子孫の終了・回収を照合し、確認できてから同じ担当を再開する。[runnerの回収手順](../../../ops/lib/README.md#状態確認停止中断からの復旧) |
| 自律親の起動応答が失われた | `delegate` が返した予約・起動記録と結果ID | 元の `delegate` と同じ入力で、保存済みの予約または起動記録を確認する。起動結果欠落の通知は `receive-worker` で受領する。[registry欠落時の復旧](../../../ops/dispatcher/README.md#registry欠落からの復旧) |
| 正式レビュー・専用マージが中断した | `merge-status --run-id RUN`、対象PRの現在のHEAD・merged状態 | 同じrunの `merge-continue` で有効な保存結果と終了を回収する。正式レビューの一時障害には下記の手順を使う。記録専用runの送信前は [受入確認JSON](review.md#記録専用prをマージする) を渡す。マージ応答を失ったときはmerge commitを照合して後確認へ進む。切替前にすでにマージ済みのPRと、親待ちで止まったrunから手動でマージしたPRには `merge-confirm --prs` を使う。 |
| ログの公開だけが未完了 | `status.remaining_publications` と `publication_recovery` | `pending` は定期サービスが再試行する。`blocked` は原因を直して再照合する。[ワーカーログ](../../../ops/worker_logs/README.md#状態と復旧cli)・[判断ログ](../../../ops/decision_logs/README.ja.md#捕捉失敗と復旧) |
| Issueの進捗概要が古い | 現在の子Issue・PRと親本文 | `reconcile --repair-progress` で以前の書き込み失敗を修復する。 |

## 同じ run を結び直す

`tl parent --parent N merge-parked` で親待ちの run、対象 PR、保存された停止理由、取り得る操作を読む。`--parent` を省くとリポジトリ全体を一覧できる。`operations` は保存状態から案内する候補で、操作時には現状を改めて照合する。個別の履歴は同じ run ID の `merge-status` で確認する。

再合意、base の付替え、作成 worker の紐付けでは、現在の担当が `merge-rebind --run-id RUN --spec rebind.json` を実行する。`review-preflight --prs PR …` の `authorization.execution_basis_sha256` と各 PR の HEAD・base・閉鎖指定を照合し、未完了の全 PR を JSON に指定する。付替え先はリポジトリのデフォルトブランチとする。

```json
{
  "schema_version": 1,
  "execution_basis_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "prs": [
    {
      "number": 1250,
      "head_sha": "0123456789abcdef0123456789abcdef01234567",
      "base_ref": "main",
      "base_sha": "9876543210abcdef9876543210abcdef98765432",
      "issues": [1217]
    }
  ],
  "reason": "再合意後の対象と閉鎖予定を照合した。",
  "review_instruction": "現在の受入条件と全差分を確認する。"
}
```

作成 worker を紐付ける PR には `worker_child` を追加する。現在の統合担当の委任、同じ branch と worktree の HEAD、共通 runner の終了・回収とセッションを照合する。手動親で作成 worker の登録がない場合は、当時の委任と完了結果が保存されている元の run を `record-worker-run --child ISSUE --existing-pr PR --run-dir RUN_DIR` で登録する。保存済み結果には対象 PR の URL と完全 HEAD が必要で、現 HEAD は記録された終了時 HEAD と照合する。停止済み Issue の再開条件を満たしたら `resume` を使う。

正式レビューの対象差分・受入範囲・実行根拠のいずれかが変わった場合は、新しい条件を `review_instruction` に記す。同じ条件とレビュー資料を照合できた場合は、保存済み結果を使って現 HEAD のマージ前検証から再開する。記録専用 PR のマージ送信前は、[現 HEAD の受入確認 JSON](review.md#記録専用prをマージする) を `knowledge_evidence` オブジェクトに入れる。

結び直した run の blocker 対応や自動修正では、修正 HEAD と比較を一緒に保存する。以後に merge-base が変わった場合は親待ちになる。新しい比較を確認し、同じ run に改めて `merge-rebind` を実行する。

結び直しの結果を確認してから `merge-continue --run-id RUN --instruction-file FILE` を実行する。未解決の異議への判断には [判断JSON](review.md#通知を受けたら) を使う。記録専用 PR は受入確認 JSON を FILE に指定する。マージ送信の記録がある run は、保存済みの merge HEAD と GitHub のマージ結果を照合したうえで後確認へ進む。

## 正式レビューの再試行

`review_usage.rounds` の終了理由と `review.round` を読み、[再試行の条件と上限](../../../ops/review/README.md#正式レビューの障害復旧)を確認する。障害解消後、指示ファイルに続行理由を記し、`merge-continue --run-id RUN --retry-review ROUND --instruction-file recovery.md --wait` を実行する。起動ロックの記録がない旧runでruntimeの結果も見つからない場合は、終了未確認として保留する。前回の作業領域が残っている場合は、ランナーの終了確認後に該当runのworktreeとGit登録を照合し、回収後に同じラウンドを指定する。

次のラウンドの予約後にcontrollerが中断した場合は、通常の `merge-continue --run-id RUN --instruction-file recovery.md` でそのラウンドを継続する。

### ワーカーの引継ぎと版移行

`delegate` が共通ランナーの実行ファイルを理由に起動前拒否した場合は、エラーが示すファイル（世代の `agent_exec.sh`・`agent_runtime.py`、または `~/.local/state/tennis-lab-agents/runtime/bin/tl`）を [Stable Coreの手順](../../../ops/native/README.md#初回移行) で整備して再実行する。

`runtime_unconfirmed` の手動起動は、`delegate` または `tl worker-status` が返した `run_dir` を `cancel-worker-launch --child CHILD --run-dir RUN_DIR` で指定できる。複数担当なら `--worker` も指定する。最新の予約を照合し、ランナーの消滅とrun dirの不在を確認できた場合に、ログ捕捉を `worker_failed / not_started` として終結して起動予約を取り消す。その後は同じ委任で元の `delegate` を再実行する。消滅を確認できない場合やrun dirが存在する場合は、runnerの終了と回収の照合へ進む。

正式レビューの修正ターンも確認済みの未起動予約を取り消せる。同じ修正ID・PR・指示で元のrunから再開すると、新しいrun dirを割り当てる。取消済みのログは `worker-log-status` で確認できる。

通常の修正は同じワーカーのsession・branch・worktreeで継続する。手動委任で元sessionが使えないと保存記録から確かめた場合は、`delegate --replace-session --result-id ID --instruction-file next.md --restart-evidence-file reason.md` で元の結果ID、次の指示、終了・再開不能の証拠を渡す。

旧Astra担当に修正が残るときは、終了・回収を確認し、元のPR・branch・worktree、残るblockerと検証結果を引き継ぐ。手動は `delegate --reserve-only --handoff-from-astra 旧委任ID --restart-evidence-file 引継ぎ文` のあと通常の `delegate`。自律は `delegate --handoff-from-astra 旧委任ID --restart-evidence-file 引継ぎ文`。各コマンドには通常の担当・worktree等の引数も渡す。

CLI更新後は新しいcheckoutから同じstateを使う。version 1のregistryを移す場合は全親の呼出元を揃えてから `state-migrate`。退避した `registry-v1.backup.json` には移行後の更新が含まれないため、復旧時は現在の親別記録と照合する。
