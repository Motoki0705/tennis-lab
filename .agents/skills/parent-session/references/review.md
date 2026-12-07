# レビューとマージ

## 依頼する前に

正式レビューを予定する作業では、着手前に `tl parent --parent N review-preflight --issues ISSUE …` で、閉鎖予定の Issue が現在の作業対象に含まれることを照合する。PR 作成後は `--prs PR …` を渡す。両方を指定すると、閉鎖指定を予定と照合できる。記録専用 PR は `review-preflight --operation merge-knowledge --prs PR … --evidence-file verified.json` を使う。保存済みの受入確認には `--evidence-ref` を使える。

事前検査は `errors` と `prs[].errors` に共通・PR ごとの拒否理由をまとめる。同一の進行があれば `existing_progression` を返す。結果の登録や controller の起動は、後続の `review-request` または `merge-knowledge` で行う。

人間がレビューするPRは、検証結果と残る判断を付けて人間へ渡す。自動マージを任されたPRでは、`AGENT_AUTO_MERGE=1`、担当・実行根拠、対象Issue・PRの `needs-human` と停止状態を確認する。自動進行自身がこれらの制御を変更することはない。

親は [receive-worker](workers.md#委任と受領) で統合担当の終了と回収を確認し、PRのclosing対象・branch・HEADを元の受入条件と照合する。ローカル検証済みのready PRに `review-request` を出し、正式レビューとマージ進行へ渡す。ドラフトは準備が整ってからreadyにして依頼する。

原要件・影響先を `--instruction` または `--instruction-file` で渡す。対象HEADの検証結果・未確認事項は `--evidence-file -` で標準入力から、保存済みnoteは `--evidence-ref` にSHAまたはURLで指定する。依頼と同時に成果を記録する。`review-request --prs … --wait` で依頼すると、最初の通知または完了まで待つ。正式reviewerはSol（[agents.conf](../../../ops/lib/agents.conf) の `REVIEW_AGENT` が選ぶ）。複数PRをまとめる場合も、各PRの正式レビューは有効な結果1回で確定し、依頼の再送には既存runが返る。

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

待機と続行には同じrun IDで `merge-status`、`wait-merge`、`merge-continue` を使う。コンフリクトがある場合、ローカル検証が失敗した場合、または比較元が `main` の祖先だと確認できない場合は `parent_wait` になる。マージ送信前なら、PRブランチを修正または `main` を取り込み、新HEADでPR本文の実行証拠と親の受入確認を更新する。同じ形式のJSONを `merge-continue --run-id RUN --instruction-file verified.json --wait` に渡す。マージ応答喪失の再照合だけを続けるときは、同じrunに続行理由を渡す。

保留中のPRが実装混在に変わったら、`review-inspect` で候補になったことを確認し、通常どおり `review-request` を行う。CLIはPRがopenで未マージ、専用controllerが停止済み、マージ送信の記録がないことを確認したうえで、そのPRの専用予約を `transferred` として終え、正式レビューに渡す。送信済みの場合は専用runでマージ結果を照合する。

マージ後はmerge commitと関連Issueの状態を確認し、結果は `status.completion.knowledge_merges` で参照できる。Issueを閉じるPRでは `closed/completed` の確認が必要。実装PRに付随する記録PRでは、参照したIssueの観測状態を表示する。

## 通知を受けたら

手動親には、登録済みのClaude socketまたはCodex queueへ自動進行の呼び鈴が届く。Claudeとagyではhookにも未確認件数が出る。通知のrun IDを使い `merge-status --run-id RUN` でイベントと配送状態を確認する。 [手動親への通知](../../../ops/review/README.md#手動親への通知)

| 観測 | 次の操作 |
|---|---|
| blocker 0件、`gate_wait`、`dependency_wait` | CLIがPR形状・人間制御・先行Issue/PRを確認してマージへ進む。PRのminorは任意の改善提案として読める。待ちの間は独立作業を進め、次の通知を `wait-merge --run-id RUN --after 通知ID` で受ける。 |
| `blocker` | `merge-status --run-id RUN` の `review.result.blockers` を確認し、採用した指摘を統合担当へ渡す。`receive-worker` で終了結果を受け取り、修正commitとローカルの回帰テストまたは再現結果を元の指摘と照合する。対象外と判断した指摘には理由を記す。受入条件の変更が必要なら人間に確認する。blockerの対応をまとめ、同じrunに `merge-continue --run-id RUN --instruction-file fixes.md --wait` を出す。 |
| 競合・PR形状エラー | CLIは登録された作成ワーカーの同じsessionを修正ターンのhighで再開し、push後は新HEADのマージ前検証へ戻る。自動修正はPR単位で上限3回。修正ターンが報告なしに終わった回も数え、`repair_failed` で親へ返る。親が修正をpushしたら `merge-continue` で現HEADの確認から再開する。作成ワーカーがない場合や上限に達した場合は、親が失敗箇所と残作業を判断する。 |
| `parent_wait` | `merge-status --run-id RUN` のイベントと理由を読む。再合意、base 付替え、作成 worker の紐付けは [同じ run の結び直し](recovery.md#同じ-run-を結び直す) へ進む。停止中の run は `merge-parked` で一覧できる。 |

一時障害で正式レビューの結果が出なかった場合、`merge-continue --retry-review ROUND` を同じrunに明示して再試行できる。[終了・回収の照合と再試行上限](../../../ops/review/README.md#正式レビューの障害復旧)を参照する。

`merge-continue --prs` で一部のPRを再開するときも、controllerは同じレビューrunに含まれる全PRのリースを取る。手動ワーカーの監視と競合したら、表示されたPRの `receive-worker` の結果を照合してから続行する。起動後の競合は `parent_wait` の通知に対象PRと理由が残る。

`merge-status` の `review.result` で `blockers`・`minors`・`unchecked` の内容を読める。通知の `review_counts` にはそれぞれの件数が載る。指摘の基準は [正式レビュー結果](../../../ops/review/README.md#正式レビュー結果) を参照する。

正式レビューの承認またはblockerへの明示続行後、PR形状（open・ready・競合なし・branch/base/closing一致）・人間制御・先行依存が揃えばそのHEADを指定してそのままマージする。コンフリクトがなければ `main` の前進で取り込みをやり直さない。マージ後はmerge commitと対象Issueの `closed/completed` を確認する。この後確認と、親全体の [受入](finish.md) は別の記録になる。

回数・時間・コストを調べるときは `merge-status.review_usage` を読む。各回の起動、延べ実行時間、入力・キャッシュ済み入力・出力と、PRごとのマージ観測までの経過時間を区別する。
