# 止まったとき

まず `tl lead status <Issue番号>` と `git status` で、今の事実を見る。`assignment` で名簿上の担当状態、`records` で作業記録の場所を確かめる。切替直後に作業記録がまだなければ[切替と再開](../../../ops/lead/README.md#切替と再開)を参照する。

| 起きたこと | 確かめること | 次の一手 |
|---|---|---|
| `start` が拒否された（別のセッションが担当中） | 掲示板の名簿（`tl lead board agents`） | 担当中の相手に掲示板で連絡する。相手が渡すなら `handoff` |
| `start` が拒否された（前の担当が終了・解除済み） | 前の終了メモ、Issue、PR | 残りを確かめて `tl lead handoff <N> --accept --summary … --note-file …` |
| `start` が拒否された（Issue が閉じている） | 閉じた理由 | 人間に確認する。再開するなら Issue を開け直してもらう |
| 担当は適用されたが `applied_with_problems` が返った | 返ってきた項目と修復手順 | 担当を照合してから、作業記録なら同じコマンドを再実行する。名前は同じ会話で `start`、表示は `tl lead display sync` で同期する |
| ワーカーが `failed` で返った | `turn_end_reason`、`final`、worktree の差分 | 途中までの差分が使えるなら自分で仕上げる。続けさせるなら `worker send` |
| ワーカーが `usage_limit` で返った | Codex の利用枠 | Claude サブエージェントに切り替えるか、自分でやる。人間に知らせる |
| ワーカーが `worker_busy` で拒否された | 同じ名前のワーカーの実行中のターン | 終わるのを待つ。止めるなら `worker stop`。同じワーカーのターンは同時に1つ |
| ワーカーが `worker_branch_changed` で拒否された | 自分の worktree の今の branch | `--in-place`・`--read-only` のワーカーは始めた branch でだけ続く。branch を戻すか、別の名前で `worker start` |
| ワーカーの `effective` が `selected` と違う | 指定した model・effort | 許可組（agents.conf）にある組を指定し直す。結果は使わない |
| リードのセッションが落ちた・再開した | `tl lead status`、`tl lead worker list`、`tl lead board whoami` | `tl lead worker result` と `tl agent-runtime status --run-dir <場所>` で残った実行と結果を照合する。必要時のみ `tl lead worker stop` で停止を確認し、未回収の成果を保全してから続ける。同じ会話なら担当はそのまま。別の会話なら前任の停止を確認して `tl lead handoff <N> --accept --recover --summary … --note-file …` |
| レビューが失敗した（`review_failed`） | 返ってきた理由と run の場所 | 原因（HEAD のずれ、未コミットの変更や未追跡のファイル、枠切れ）を直して `tl lead review` をやり直す |
| レビューが `review_in_progress` で拒否された | 背景で動いている自分のレビュー | 終わるのを待つ。同じIssueのレビューは同時に1つ |
| レビュー・マージが「PRがIssueを参照していない」で拒否された | PR本文 | 本文に `Closes #<N>` か `Refs #<N>` を足す |
| `gate` が HEAD の不一致で通らない | レビュー後に増えたコミット | その HEAD でもう一度 `tl lead review` |
| `gate` が `needs-human` で通らない | 誰が・なぜ付けたか | 人間の判断を待つ。自分でラベルを外さない |
| 掲示板に未読・質問が来た | 本文とスレッド | 作業の区切りで読み、質問には返信する（[掲示板](board.md)） |

対処が分からないときは、分かっている事実（対象・版・どこまで適用されたか）を人間に示して聞く。記録を書き換えて検査を通すことはしない。
