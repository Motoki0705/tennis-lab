# レビューとマージ

## 依頼する前に

正式レビューを予定する作業では、着手前に `tl parent --parent N review-preflight --issues ISSUE …` で、閉鎖予定の Issue が現在の作業対象に含まれることを照合する。PR 作成後は `--prs PR …` を渡す。両方を指定すると、閉鎖指定を予定と照合できる。記録専用 PR は `review-preflight --operation merge-knowledge --prs PR … --evidence-file verified.json` を使う。保存済みの受入確認には `--evidence-ref` を使える。

事前検査は `errors` と `prs[].errors` に共通・PR ごとの拒否理由をまとめる。同一の進行があれば `existing_progression` を返す。結果の登録や controller の起動は、後続の `review-request` または `merge-knowledge` で行う。

人間がレビューするPRは、検証結果と残る判断を付けて人間へ渡す。自動マージを任されたPRでは、`AGENT_AUTO_MERGE=1`、担当・実行根拠、対象Issue・PRの `needs-human` と停止状態を確認する。自動進行自身がこれらの制御を変更することはない。

親は [receive-worker](workers.md#委任と受領) で統合担当の終了と回収を確認し、PRのclosing対象・branch・HEADを元の受入条件と照合する。ローカル検証済みのready PRに `review-request` を出し、正式レビューとマージ進行へ渡す。ドラフトは準備が整ってからreadyにして依頼する。

`review-request --prs PR …` で依頼する。CLIが親・子の要件、PR本文の検証記載、PRと完全HEADが一致する受領済みワーカー結果を揃える。重点があれば `--instruction` または `--instruction-file`、依頼理由は `--reason` で添える。`--wait` は最初の通知または完了まで待つ。正式reviewerはSol（[agents.conf](../../../ops/lib/agents.conf) の `REVIEW_AGENT` が選ぶ）。各PRの有効な正式レビューは1回で、依頼の再送には既存runが返る。

## 記録専用PRをマージする

[作業者が分けた記録PR](workers.md#ナレッジ記録prの作成) は `review-inspect --prs …` の `review_candidates` から除外される。`review-request` でも専用操作を案内する。比較を確定できないPRは正式レビュー候補に残り、理由は `scope.reason` に出る。

親は対象Issueの受入条件をPRの現差分と照合し、[PR本文の実行証拠](workers.md#ナレッジ記録prの作成) を確認する。実行が必要ならコマンドと結果を現HEADで確認し、`execution` を `verified` とする。実行を伴わない受入は `not_required` とする。選択した各PRの番号・完全SHA・確認結果を次の形式で保存し、`merge-knowledge --prs 1250 --evidence-file verified.json --wait` で渡す。保存済みnoteには同じJSONを記し、`--evidence-ref` で参照できる。

```json
{
  "schema_version": 1,
  "prs": [
    {
      "pr_number": 1250,
      "head_sha": "0123456789abcdef0123456789abcdef01234567",
      "acceptance": "verified",
      "execution": "verified",
      "summary": "指定した評価32件の出力をPR本文のログと照合した。"
    }
  ]
}
```

CLIは本文の閉鎖指定とGitHubが認識する閉鎖対象を照合し、すべてが担当範囲内であることを確認する。PRタイトルやコミットメッセージから閉じるIssueも本文に明記する。別リポジトリへの閉鎖、未解決の指定、本文にない閉鎖対象、実装付随PRの閉鎖指定があれば保留する。PR CIは使用せず、controllerが対象比較に対してローカルで `kg_validate.py --check-summary --base-ref <base>` と `kg_repro_paths.py` を実行し、検証済みの比較元が `main` の祖先であればマージする。マージ直前に、実行根拠、`AGENT_AUTO_MERGE`、`needs-human`、停止指定、閉鎖対象とPR本文、比較元の祖先関係を再照合する。

次の結果は `receive-worker --run-id RUN` で受け取る。コンフリクトがある場合、ローカル検証が失敗した場合、または比較元が `main` の祖先だと確認できない場合は `parent_wait` になる。マージ送信前なら、PRブランチを修正または `main` を取り込み、新HEADでPR本文の実行証拠と親の受入確認を更新する。同じ形式のJSONを `merge-continue --run-id RUN --instruction-file verified.json` に渡す。マージ応答喪失の再照合だけを続けるときは、同じrunに続行理由を渡す。

保留中のPRが実装混在に変わったら、`review-inspect` で候補になったことを確認し、通常どおり `review-request` を行う。CLIはPRがopenで未マージ、専用controllerが停止済み、マージ送信の記録がないことを確認したうえで、そのPRの専用予約を `transferred` として終え、正式レビューに渡す。送信済みの場合は専用runでマージ結果を照合する。

マージ後はmerge commitと関連Issueの状態を確認し、結果は `status.completion.knowledge_merges` で参照できる。Issueを閉じるPRでは `closed/completed` の確認が必要。実装PRに付随する記録PRでは、参照したIssueの観測状態を表示する。

## 通知を受けたら

結果は `receive-worker` で受け取る。通知に記載された `--result-id` で特定の出来事を受け取れる。CLIは作成ワーカーの同じsessionへblockerを渡し、全件の対応が確定すると新HEADのマージ前検証へ進む。修正後も元の正式レビューを使う。 [手動親への通知](../../../ops/review/README.md#手動親への通知)

| 観測 | 次の操作 |
|---|---|
| `blockers_resolved`・`completed` | `event.blocker_responses` に指摘、修正commit、検証結果、親が判断した理由が残る。`completed` はマージと関連Issueの終了を確認した結果。同じワーカーに続きがある場合は [自動修正後の再開](../../../ops/parent/README.md#ワーカーの起動と受領) を使う。 |
| `blocker_objection` | PRと指摘IDごとに理由を読み、`withdraw` で取り下げるか、`request_fix` で修正を求める。受入条件・範囲・合意の変更は人間に確認する。 |
| `parent_wait` | 理由と `next_actions` を読む。作成ワーカー不在・再開不能・報告欠落でも未解決の指摘が残る。親が修正を取りまとめた場合は、確認したHEADと検証を `confirm_fix` で渡す。再合意やbaseの付替えは [同じ run の結び直し](recovery.md#同じ-run-を結び直す) を使う。 |
| `pr_withdrawn` | 閉じた未マージPRの進行を取り下げた記録。未解決の指摘には `pr_withdrawn` と取り下げ理由が残る。 |

判断は `merge-continue --run-id RUN --blocker-decisions decisions.json` で渡す。CLIが指摘ごとの判断と理由を判断ログにも保存する。PRを絞る場合は判断の対象PRをJSONに記す。

```json
{
  "schema_version": 1,
  "decisions": [
    {"pr": 1250, "id": "B1", "action": "withdraw", "reason": "合意した入力では再現しない。"},
    {"pr": 1250, "id": "B2", "action": "request_fix", "reason": "受入条件にある再現例で失敗する。"}
  ]
}
```

`confirm_fix` には上の4項目に加え、現在のPRの完全SHAを `head_sha`、確認した検証を `verification`（`status` と `summary` の配列）で渡す。複数PRにまたがる指摘は、同じIDについて該当する各PRの対応を確定する。

親が競合を解消してpushした場合も、修正済みの全指摘について新HEADで検証し、それぞれの `confirm_fix` を同じ判断JSONに入れる。全指摘を取り下げたPRでは、`id` を省き、`action` を `confirm_head` として、PR・理由・新HEAD・検証を渡す。この操作で元の正式レビューから続行できる。

`merge-hold --run-id RUN --reason '確認する理由'` で、以降の自動修正起動とマージ送信を保留できる。開始済みの操作は結果が戻った時点で照合する。旧世代の稼働中に保留対応を確認できない場合はCLIがエラーを返す。`merge-status --run-id RUN` に保留理由と対応表が残る。再開には判断JSONまたは中断理由に対応する `--instruction-file` を使う。

修正回数の上限では `repair_usage` を読み、指摘の修正を続ける判断を `request_fix` で渡す。検証再開の上限では `--instruction-file` で同じ作成ワーカーに待機結果を渡す判断を記す。続行で新しい回数枠が始まる。

PRをGitHubでマージせずに閉じ、controllerの停止を確認した後、`merge-abandon --run-id RUN --pr 1250 --reason '取り下げ理由'` を実行する。`merge-status` で対象の `stage: withdrawn` と指摘を確認する。ほかのPRの進行は続けられる。受入証拠が取り下げたPRに付いていた場合は、マージ済み成果を確認して `verify-result --child CHILD --pr MERGED_PR --evidence-file FILE` にその検証を登録する。

競合・PR形状の自動修正や障害からの復旧は `parent_wait` の理由に従う。正式レビューの結果自体が出なかった場合は [再試行の条件と上限](../../../ops/review/README.md#正式レビューの障害復旧) を確認する。マージ完了後は親全体の [受入](finish.md) に進む。

回数・時間・コストを調べるときは `merge-status.review_usage` を読む。各回の起動、延べ実行時間、入力・キャッシュ済み入力・出力と、PRごとのマージ観測までの経過時間を区別する。
