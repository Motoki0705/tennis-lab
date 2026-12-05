# 記録と終了

| 何が変わったか | 記録先 |
|---|---|
| 子の局所的な観測・検証 | 子IssueまたはPR。自由文の根拠は `note` に残せる。機械証拠はCLIが親ごとの証拠用Issueに保存する。 |
| 結果を受けて親が次の行動を選んだ | `decide` に観測結果と判断を結び、返された判断IDを対応する操作へ渡す。保存済みnoteや計画回答は参照で使える。[判断の入力形式](../../../ops/decision_logs/README.ja.md#親の判断を明示記録する) |
| 人間への質問 | [掲示板](#人間の判断を待つとき)に登録する。 |
| 実質的な合意変更、全体を変える発見、最終成果 | `notify`。方針変更には影響先と次の操作を書く。`evidence` はこの親の検証済み機械記録のコメントURL。同じ内容の再送は同じkey・specを使う。 |
| Issue・Projectの現在地 | `sync` はGitHubの実状態から親本文を更新する。Projectを運用している場合は節目を `project-sync` でプレビューし、内容を確認して同じspecを `--apply` する。[Projectの入力と節目](../../../ops/project_progress/README.md#導入更新の入口) |

## 関門不合格と原因調査

関門が不合格なら、合格を前提とする後段を実行しない。

原因調査に入る前に、どの観測なら採否、受入条件やその判定、研究結論が変わり得るかを確認する。
変わり得る判断がなければ、すでに得た一次証拠と、原因を未特定のままにする理由や後段の欠測理由を記録して終える。

関門不合格後に例外計測を行う場合は、変わり得る判断とその観測条件、追加費用の見積もり（GPU時間など）、承認範囲（計測内容・実行条件・上限）を、実行前に `decide` の判断記録に残す。
合意内の例外は親が判断する。目的・受入条件・予算が変わる場合は、[人間と改めて合意](#人間の判断を待つとき) してから実行する。

## 人間の判断を待つとき

回答待ちにするのは、合意の確定・変更と不可逆な操作のうち、人間の回答に依存する作業だけ。
作業を保留する質問は必ず[掲示板の `question`](../../../ops/board/README.md#人間への質問)に登録する。
回答が必要な操作、選択肢と推奨、待つ間に進める作業を具体的に書く。同じ質問を会話でも尋ねられる。
合意内で可逆な選択は推奨案で進み、判断と根拠を記録する。

会話で回答を得たら、同じ質問を `board resolve` で回答済みにする。Webでの回答は元の質問への返信で記録される。
合意・承認の転記は[人間の確認を記録する](ownership.md#人間の確認を記録する)に従う。
合意変更などを `notify` で公開する際は、必要に応じて `resolves` に `board:質問ID` を添える。
Webで得た回答は `details.answers` の `source` に `board:回答ID`、`quote` に投稿の原文を入れる。CLIは送信者・宛先・原文と
`resolves` の質問との対応を照合する。会話で得た回答は、その会話を出典にする。
旧 `notify` に保存済みの質問は読み取り専用で、従来のkeyを `resolves` で参照できる。
未公開の旧質問は `status.notifications` に `archived` と表示し、引き続き回答を求める場合は掲示板に登録する。

## 全体の受入

1. マージ済みPRと対応するIssue、マージ後確認、未終了ワーカーを照合する。取消・duplicateの子は理由と引継ぎ先を確認し、達成した成果から区別する。ログの公開は `saved_to_main` 等で別途確認し、未公開分は再開先を残す。
2. `status.completion.requirements` の `available`、`basis_ref`、`criteria` を読む。**全IDを一度ずつ**finishの `acceptance` に入れ、項目ごとに根拠を付ける。`available: false` のときは `reason` を読み、本文の受入条件と合意の差を解消してから再取得する。未確認は `unverified`、未達は `unmet` として残す。
3. 全項目が `met`、`remaining_required` が空になったら、version 2の受入JSONに根拠コメントURLの配列 `evidence` を添える。マージ済みPRは自動で成果物に入る。追加の成果物は `artifacts`、回答済みの質問の参照は `resolves`。
4. 手動親は `release --ended --spec -`、自律親は `workflow-report --spec -` に同じ形式のJSONを渡す。CLIが通知を生成し、親Issueへの公開を確認してから受入と終了を記録する。途中失敗は同じ入力で再開できる。入力例は `release --help`。担当を渡す段階なら、残件と再開先を [引継ぎ](ownership.md#引継ぎ) に残す。
5. 手動親の終了応答と明示再開の応答で `publication_exit` を確認する。`remaining_complete=true`、`error=null`、`remaining=[]` が揃えば残件ゼロを確認できる。照合エラーがあるときは `error` と残件を確認し、照合できなかったログを調べる。残っているログは `resume_command`（workerログ）または `decision_resume_command`（判断記録）から公開する。別の担当中の親が判断記録を回収するときは `RECOVERY_PARENT` を自分の親番号に置き換える。[終了checkpointと回収](../../../ops/worker_logs/README.md#続行一括回収終了checkpoint)

## 次回改善

親の運用に関する改善点は[集約Issue](feedback.md)へ記録し、`improvement` は担当タスクの成果に関する改善に使う。

今回の未達は `remaining_required` に残す。独立した改善候補は `improvement --purpose 目的 --evidence 根拠 --scope 範囲` で控え、finishの `improvements` で全候補を参照する。候補なしも `reviewed: true, candidates: []` を明示する。

提案したい候補だけ、返されたkeyを使い `improvement --key KEY --spec -` で受入条件などを具体化してから `improvement-propose`。人間の判断は元発言・出典・対象revisionとともに `improvement-decide` に保存する。人間が取り出しを指示したら `improvement-extract` で承認分を一つの親へ移し、新しい親は `agree --improvement-approval` で根拠を受ける。元親は次回改善の判断待ちを理由に再開しない。
