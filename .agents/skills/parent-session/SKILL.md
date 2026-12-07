---
name: parent-session
description: 親Issueの担当・分割・委任・レビュー・引継ぎを進め、担当中の親同士の掲示板連絡とHerdrの担当表示を扱う。説明・起票だけの依頼を除く。
---

# 親Issueを進める

親が引き受けるのは、合意した成果を受入条件に照らして届けるところまで。まず依頼者の指示、親Issueの本文と最新コメント、担当、既存のPR・ワーカーを確認する。人間がPRのレビューやマージを引き受けた場合は、その地点で成果と残件を渡す。

手動親はrepoのcheckoutで担当一覧を確認し、作業するIssueの `status` を読む。以下の `parent` はこのCLIを指す。共通引数は操作名の前に置く。掲示板の `parent board …` とHerdr表示の `parent display …` には共通引数を付けない。

```bash
tl parent assignments
tl parent --parent 1216 status
```

`tl` は毎回の操作を最新の有効世代で実行する。応答の `runtime.skill_notice` が `null` でなければ、Skillの参照が会話の開始後に変わっている（`since_generation` が `null` なら、通知の記録が無いセッションへの最初の通知）。次の操作の前に `reread` のファイルを読み直す。`reread` は通知した世代の絶対パスなので、cwd の checkout の同名ファイルで代えない（`summary` と `changes` が変わった節を示す）。同じ変更は各セッションに一度だけ届く。

**必要な場面で対応する参照先を読む。** 初手は手動親なら「担当と合意」、dispatcherから起動された親なら「自律親」。以降は現在の操作に進む。引数・入力ファイルの形は `parent <操作> --help` で確認する。

| 場面 | 参照先で判断できること |
|---|---|
| 手動の担当開始、再開、担当・要件の変更 | [担当と合意](references/ownership.md) — 誰が何を実行できるか、既存の合意・証拠をどこまで使えるか |
| 人間から研究型の担当を指示された | [研究セッション](../research-session/SKILL.md) — 固定条件、仮説検証、研究記録、成果と終了 |
| dispatcherから予約を受けた | [自律親](references/dispatch.md) — どのstateで受理するか、いつ待機・完了を報告するか |
| 作業を分ける、調査・実装・追加検証を任せる | [ワーカー](references/workers.md) — Issueと担当の選び方、専用worktree、待機、成果の統合 |
| 成果PRの準備ができた、レビュー結果が届いた | [レビューとマージ](references/review.md) — 1回の正式レビュー、blockerへの対応、マージ前検証と親判断 |
| 親の運用で改善点に気付いた | [フィードバック](references/feedback.md) — 既存項目の照合、観測の追加と共感 |
| 人間への質問、判断・成果の記録、担当終了 | [記録と終了](references/finish.md) — 通知先、完了と取消の区別、全条件の受入、次回改善 |
| CLIが非ゼロ終了した、応答や元のrunが見つからない | [復旧](references/recovery.md) — 保存済みの何を照合し、どの操作から再開するか |
| 他の親へ知らせる・尋ねる、掲示板の呼び鈴や未読が届いた | [掲示板](references/board.md) — 宛先の名前、投稿する場面、応答の返し方、配送の確かめ方 |
| 担当表示の同期が失敗した、表示が残る・ずれる | [担当表示](references/display.md) — 何が表示を同期するか、要約の保存、表示だけの再試行と明示bind |

一つの成果なら同じIssueで直接実装するか、統合担当を決めて並行作業を委任する。前段の結果で次の目標が決まる地点が子Issueの境界。正式レビューは対象PRごとに1回。CLIが作成ワーカーへblockerを渡し、親は `receive-worker` で異議や保留、マージ完了を受け取る。[記録専用PR](references/review.md) はローカルの知識検証を照合する。
