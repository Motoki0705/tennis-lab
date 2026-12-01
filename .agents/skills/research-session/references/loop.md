# 研究を進める

1. 研究issueの固定条件と関連する [knowledge](../../../../knowledge/README.md) を読み、現行実装とボトルネックを確認する。baselineの版と評価を照合し、条件が異なる既存測定は固定条件で測り直す。開始時に [論文・OSSを調査する](external-knowledge.md)。
2. 初回は [研究記録](records.md) を用意する。`state.md` の現在地、`ledger.md` の試行と失敗、`hypotheses.md` の未決の候補を読み、今回の仮説・変更・期待する改善・評価方法を定める。期待効果と、結果が次の判断を変えるかを見て選ぶ。
3. [実験ワーカー](#実験ワーカーに任せる) に委任する。必要な場合に限って複数の候補を並べ、それぞれに専用worktreeと独立した出力先を使う。
4. 評価対象・seed・コマンドと差分を確認して [観測と解釈を記録](records.md) し、[主張チェックリスト](evidence-checklist.md) に照らす。失敗・中断・棄却の根拠も記録する。副指標と合意した下流への影響を確認する。
5. 観測から、改善の深化、別手法の探索、棄却、組み合わせのどれを次に試すか決める。改善が止まった、類似仮説が続く、失敗原因を絞れないときは [外部知識](external-knowledge.md) を入れる。親が判断し、目標、残予算、停止条件を照合して続ける。
6. 有効な結果が出たら [再現検証と取り込み](#成果の確定と連絡) へ進む。停止条件を満たせば [終了](#終了と再開) へ進む。

## 実験ワーカーに任せる

親は実験IDを割り当て、研究issueの固定条件、今回の仮説・変更・期待効果・評価、関係する失敗、
出力先と報告内容を具体指示にする。評価コード・GT・固定データへの変更禁止をパスで示す。
仮説の選択や閾値の調整には合意したvalを使い、候補選択後の独立した検証で最終testを使う。

GitHubの正式な親子関係を持たない研究issueを実行対象にする。`--child` は研究issue自身の番号を渡す。
まず `primary` を予約し、別のワーカーは `e002` のように名前を変えて既存CLIで起動する。
`base_sha` は今回の基準commit、`experiment_brief` は具体指示のファイル。

```bash
tl parent --parent "$research_issue" run-worker \
  --child "$research_issue" --worker "$experiment_worker" \
  --from "$base_sha" --prompt-file "$experiment_brief"
```

初回は `--from` で作った専用worktreeを使う。同じ実験の続きは既存worktree・ワーカーを指定して
`run-worker --resume` で再開する。親の起動・待機・回収は [parent-sessionのワーカー手順](../../parent-session/references/workers.md) を使う。

- 親が共有queueの稼働を確認し、ワーカーはローカルGPUの学習・評価・smokeを [training queue](../../training-queue/SKILL.md) に投入する。`--issue` は研究issue、`--provider` と `--session` は実行元を指定する。ワーカーからqueue workerを起動しない。Colabは人間が指定した場合に [Colabの手順](../../tennis-colab/SKILL.md) を使う。
- 実験担当は測定値・条件・ログ・job IDと、再現に必要なcommitや差分を返す。親は [待機結果](../../parent-session/references/workers.md#ciローカルqueueの待機) と成果物を照合する。
- 実験の基準commitから実行commitまでの `git diff --name-status` と `git diff` を読み、作業ツリーの `git status --short` も確認する。禁止パスとともに、許可された設定変更による評価コード・GT・データ版の差し替えがないか実行コマンドと記録で照合する。条件違反の測定は比較から外し、その理由を残して固定条件でやり直す。

## 成果の確定と連絡

候補を選んだら、実装から独立した担当が、別のworktree・出力先で、確定したcommit・config・データ版・seed・
評価コマンドから再現検証する。探索用valと最終test、副指標、必要な下流評価を照合する。
再現した結果を [研究記録とknowledge](records.md#確定した知見を昇格する) に残す。
採用したコードは、親が [正式レビューとマージ](../../parent-session/references/review.md) に載せる。
既定モデルの切替や許可範囲外への変更など、既存の人間承認が要る操作は承認を得てから進める。

### 研究を続けながらPRを取り込む場合

現行の親CLIでは、通常PRの `review-request` は作業対象のIssueを閉じる指定を求める。
記録専用の `merge-knowledge` は、作業対象を閉じるPRか、その実装PRに付随する記録PRを受け付ける。
研究issueへの参照だけを持つ中間PRや終了時の記録PRは、現行CLIでは拒否される。
正式な子を作ると、親CLIの作業対象が研究issue自身から子へ変わる。
この状態で成果が確定したら、レビュー・マージの経路を決めるまでPRと実行証拠を保持する。

### 人間に知らせる

進捗はdraft PRに書く。再現検証を通った成果が出たときと終了時に、研究issueへのコメントと
[掲示板](../../parent-session/references/board.md) の `info`（宛先 `human`）で知らせる。
成果時は検証結果・採否・影響・PRへのリンク、終了時は到達点・停止理由・確定した知見・残課題を伝える。
issueへの記録は [記録と終了](../../parent-session/references/finish.md) の通知手順に沿う。
固定条件の変更や承認の判断が必要になったら、同じ手順の掲示板の質問を使い、依存する操作を保留する。

## 終了と再開

目標達成、予算到達、人間の停止、または改善の収束で、次の実験の投入を止める。収束と判断した場合は根拠も記録する。
実行中の実験やjobは [ワーカーの停止・回収](../../parent-session/references/workers.md) に従って扱い、
合意条件に対する到達点と未達、意思決定、消費予算をまとめる。
残る確定知見と終了時のまとめを昇格し、記録PRを確定させて最終報告を公開する。
担当の終了は [parent-sessionの全体の受入](../../parent-session/references/finish.md#全体の受入)
に従い、未達や中断の扱いと区別する。研究issueのcloseは人間が報告を確認して行う。

中断・交代後は、研究issue本文の固定条件と合意の版、記録branchの最新 `state.md`・`ledger.md`、
`tl parent --parent "$research_issue" status` を照合する。記録中のPR、worktree、worker、queue jobの現状態を確認し、
結果を回収してから残予算と次の一手を更新する。既に稼働中の実験はそのまま引き継ぐ。
担当が変わる場合は [引継ぎ](../../parent-session/references/ownership.md#引継ぎ) を使う。
