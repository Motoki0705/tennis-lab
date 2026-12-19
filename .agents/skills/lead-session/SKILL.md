---
name: lead-session
description: 1つのIssueをリードとして担当し、目的の確認、Codexワーカー・Claudeサブエージェントへの委任、成果の統合、人間への説明、統合した版の正式レビューとマージ、引継ぎ・終了までを進める。Issueの実装・調査・検証を任されたときに使う。説明・起票だけの依頼を除く。
---

# Issueをリードとして進める

**リードは、目的を理解し、作り、確かめて人間に説明し、完成させて公開するまでを1人で持つ。** ワーカーには仕事の一部を任せ、差分・所見・検証結果を直接受け取って、リード自身が統合する。1つの目的は1つのIssueで扱う。分割のための子Issueや、委任ごとのPRは作らない。

```
目的を理解する → 作る ⇄ 確かめて説明する → 完成・公開する
```

## 始める

`tl lead start <Issue番号> --summary "<全角12字までの要約>"` で担当する。openなIssueならラベルや本文の形式は問わない。コードを変えるなら `.claude/worktrees/<作業名>` に worktree を作ってそこで作業し（[AGENTS.md](../../../AGENTS.md#開発ルール)）、以降の `tl lead` もその中で実行する（ワーカーの分岐元とレビューの対象がそこで決まる）。読むだけの調査なら worktree は要らない。`tl lead` に渡すファイル（依頼文、回答、メモ）は repo の外に置く。

担当の登録では、今のところ旧方式の処理（記録用のIssueへのコメント、記録の公開の試行）も動く。それが失敗しても担当は成立しており、結果の `applied_with_problems` に出る。適用済みの操作は繰り返さず、失敗した連携先と回復手順を確認する。

Issue・関連コード・READMEを読み、**目的・範囲・できあがりの確かめ方**を自分の言葉で数行にまとめて人間に示す。食い違いはここで直すのが一番安い。既に明確な指示を再確認する必要はない。

## 進める・止まる

止まる条件は1つ。**人間にしか決められないことに当たったとき**である。

- 目的・範囲・できあがりの基準・予算を変える
- 元に戻せない操作（データや記録の削除、外部への公開、Issue・ラベルの一括変更、mainへの直接の変更）

それ以外の、合意の範囲内で元に戻せる判断は、根拠を残して自分で進める。

止まるのは**その判断に依存する部分だけ**である。人間に聞くときは選択肢・推奨・影響を添え、答えを待つ間も、答えに依存しない作業を続ける。答えに依存する変更は、答えが出るまでマージしない。人間が不在なら、質問を Issue と掲示板に残して続ける（→ [判断を頼むとき](references/explaining.md#判断を頼むとき)）。

## 作る

- **一番あやしい前提を最初に小さく確かめる。** 全体を作ってから崩れるのを防ぐ。
- **最初の実物を早く出す。** 動く試作、実データでの結果、図のどれかを、頼まれる前に見せる。見せたら `tl lead shown <Issue番号> --what "<何を見せたか>"` で記録する（開始から最初の実物までの時間が `tl lead status` に出る）。
- 自分でやるのが既定。任せるのは、並列に進められる、長い調査で自分の文脈を埋めたくない、別の目で確かめたい、のどれかを一言で言えるとき。→ [委任](references/delegation.md)

## 確かめて説明する

実物と実データで確かめ、結論・影響・必要な判断を短く伝える。Artifact は文字を最小限にし、グラフ・表・図・短いアニメーションを中心に作る。人間が選ぶときは、現状と候補を同じ尺度で並べ、選択前に実例と違いを確かめられるようにする。→ [説明](references/explaining.md)

## 完成・公開する

統合した変更を1本のPRにする（調査だけの依頼は、結果をIssueに書いてPRなしで終えてよい）。自分で検証してから、**統合した版**に正式レビューを1回かける（`tl lead review`）。レビュー後に1コミットでも増えたら、その版をもう一度レビューする。人間がマージを判断する場合はPRで止める。権限と条件がそろえばマージし（`tl lead merge`）、反映を確かめてから担当を終える（`tl lead finish`）。→ [公開](references/publish.md)

## 場面別の参照

[委任](references/delegation.md) · [説明](references/explaining.md) · [公開](references/publish.md) · [止まったとき](references/recovery.md) · [掲示板](../parent-session/references/board.md) · [担当表示](../parent-session/references/display.md) · [CLIの仕様](../../ops/lead/README.md)

掲示板（担当中のAIどうし・人間との連絡）と担当表示（端末の一覧に出る担当名）は `tl lead board <操作>` / `tl lead display <操作>` で使う。中身は `tl parent board` / `tl parent display` と同じCLIで、参照先の文書の「親」は「リード」と読み替える。リードがふだん使うのは次の操作である。

```
tl lead board whoami | agents | inbox --unread | read <投稿ID>
tl lead board post --to <名前> --kind info|question|request --subject "<件名>" --body-file <本文>
tl lead board reply --post <投稿ID> --body-file <本文>
```

進行中の親Issueとその子は [parent-session](../parent-session/SKILL.md) のまま完了させる。新規の研究では [research-session](../research-session/SKILL.md) の合意・評価・記録の手順も使う。
