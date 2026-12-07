# 研究を進める

## 研究ループの子を作る

研究issueの合意を保存したら、[通常の子issueテンプレート](../../../../.github/ISSUE_TEMPLATE/07_child.md)
に沿って、研究issueの直属に「研究ループ」の子を1件作る。受入条件は研究の終了判断、
`report.md` の保存、昇格できる知見がある場合のノード登録とする。
`loop_spec` には `create-child --help` の形式で、例えば `loop` をkeyにした入力を用意する。
`tl parent --parent "$research_issue" create-child --spec "$loop_spec"`
で作成し、研究issueの「子タスクのチェックリスト」に実番号が入ったことを確認する。
以降、`loop_issue` はこの子の番号を指す。
[記録branchとdraft PR](records.md#draft-prを更新する) を用意して実験に進む。

## 仮説を検証する

1. 研究issueの固定条件と関連する [knowledge](../../../../knowledge/README.md) を読み、現行実装とボトルネックを確認する。baselineの版と評価を照合し、条件が異なる既存測定は固定条件で測り直す。開始時に [論文・OSSを調査する](external-knowledge.md)。
2. `state.md` の現在地、`ledger.md` の試行と失敗、`hypotheses.md` の未決の候補を読み、今回の仮説・変更・期待する改善・評価方法を定める。期待効果と、結果が次の判断を変えるかを見て選ぶ。
3. [実験ワーカー](#実験ワーカーに任せる) に委任する。必要な場合に限って複数の候補を並べ、それぞれに専用worktreeと独立した出力先を使う。
4. 評価対象・seed・コマンドと差分を確認して [観測と解釈を記録](records.md) し、[主張チェックリスト](evidence-checklist.md) に照らす。失敗・中断・棄却の根拠も記録する。副指標と合意した下流への影響を確認する。
5. 観測から、改善の深化、別手法の探索、棄却、組み合わせのどれを次に試すか決める。改善が止まった、類似仮説が続く、失敗原因を絞れないときは [外部知識](external-knowledge.md) を入れる。親が判断し、目標、残予算、停止条件を照合して続ける。
6. 有効な結果が出たら [再現検証と取り込み](#成果の確定と連絡) へ進む。停止条件を満たせば [終了](#終了と再開) へ進む。

## 実験ワーカーに任せる

親は実験IDを割り当て、研究issueの固定条件、今回の仮説・変更・期待効果・評価、関係する失敗、
出力先と報告内容を具体指示にする。評価コード・GT・固定データへの変更禁止をパスで示す。
仮説の選択、閾値の調整、候補の独立した再現検証には合意した探索用valを使う。

全実験を「研究ループ」の子に委任する。記録担当の `primary` の予約を確認してから、
実験ID `E001` に対して `e001` のように、実験IDを小文字にした名前を `experiment_worker` に指定する。
`base_sha` は今回の実験の開始commit、`experiment_brief` は具体指示のファイル。

```bash
tl parent --parent "$research_issue" delegate \
  --child "$loop_issue" --worker "$experiment_worker" \
  --from "$base_sha" --instruction-file "$experiment_brief"
```

初回は `--from` で作った専用worktreeを使う。同じ実験の続きは既存worktree・ワーカーを指定して
`delegate --resume --result-id ID` で再開する。親の起動・待機・回収は [parent-sessionのワーカー手順](../../parent-session/references/workers.md) を使う。

- 親が共有queueの稼働を確認し、ワーカーはローカルGPUの学習・評価・smokeを [training queue](../../training-queue/SKILL.md) に投入する。`--issue` は委任先の研究ループの子、`--provider` と `--session` は実行元を指定する。ワーカーからqueue workerを起動しない。Colabは人間が指定した場合に [Colabの手順](../../tennis-colab/SKILL.md) を使う。
- 実験担当は測定値・条件・ログ・job IDと、専用worktreeのcommitや再現に必要な差分を返す。親は [待機結果](../../parent-session/references/workers.md#ローカルqueue長時間コマンドの待機) と成果物を照合する。
- 実験の基準commitから実行commitまでの `git diff --name-status` と `git diff` を読み、作業ツリーの `git status --short` も確認する。禁止パスとともに、許可された設定変更による評価コード・GT・データ版の差し替えがないか実行コマンドと記録で照合する。条件違反の測定は比較から外し、その理由を残して固定条件でやり直す。

## 成果の確定と連絡

候補を選んだら、実装から独立した担当が、別のworktree・出力先で、確定したcommit・config・データ版・seed・
評価コマンドから探索用valで再現検証する。主指標、副指標、必要な下流評価を照合し、
再現した結果を [研究記録](records.md) に残して [人間に知らせる](#人間に知らせる)。

### 最終testと採否

固定条件で定めた時機・回数で最終testを行う。開く前に、候補の実験ID・実行commit・config・checkpointと、
合意の版・採否規則・評価コマンドを `state.md` の事前登録欄に書いてcommitする。
結果と採否は実験記録に追記し、事前登録のcommitを参照する。

採否に最終testを含むときは、その結果で採否規則を満たした成果を取り込む。
最終testが終了時に1回なら、探索を終えてから評価する候補をまとめて事前登録し、合意した1回の評価で採否を決める。
採用と決まった成果ごとに次の手順で取り込みを進め、付随する記録PRをマージしてから次の成果に進む。
その後に [終了時の記録PR](#終了と再開) を確定する。

### 採用成果のPRを取り込む

固定条件の採否規則を満たした成果を取り込む。
既定モデルの切替や許可範囲外への変更など、既存の人間承認が要る操作は承認を得てから進める。

現行の親CLIは通常PRに作業対象の閉鎖指定を求め、記録専用PRでは閉鎖指定か実装PRとの関連付けを求める。
正式な子を作ると委任先は直属の子となるため、実験の継続と成果の取り込みにそれぞれ子を割り当てる。

1. 採用成果ごとに、研究issueの直属に「取り込み」の子を1件作る。
   採用コードをその子の実装branchに取り込み、再現根拠と検証したHEADを通常PRに残して `Closes #<取り込みの子>` を書く。
   親は [正式レビューとマージ](../../parent-session/references/review.md) に従って
   `review-preflight`、`review-request`、マージ結果の照合を進める。
2. 研究記録とその成果の [run/groupノード](records.md#確定した知見を昇格する) を、作業中の記録専用draft PRに揃える。
   本文に `Refs #<取り込みの子>, #<実装PR>` と現HEADの実行証拠を記し、readyにする。
   実装PRのマージを確認し、[記録専用マージ](../../parent-session/references/review.md#記録専用prをマージする) の
   `review-preflight --operation merge-knowledge` と `merge-knowledge` で取り込む。
   取り込んだら [同じ記録branchで次のdraftを開く](records.md#draft-prを更新する)。

### 人間に知らせる

進捗はdraft PRに書く。探索用valで再現検証を通った成果が出たときと終了時に、研究issueへのコメントと
[掲示板](../../parent-session/references/board.md) の `info`（宛先 `human`）で知らせる。
成果時は再現結果・採否の状態・影響・関連PRを伝える。予定した最終testの実施前なら、testによる判定が未実施であると明記する。
終了時は到達点・停止理由・確定した知見・残課題と `report.md` へのリンクを伝える。
issueへの記録は [記録と終了](../../parent-session/references/finish.md) の通知手順に沿う。
固定条件の変更や承認の判断が必要になったら、同じ手順の掲示板の質問を使い、依存する操作を保留する。

## 終了と再開

目標達成、予算到達、人間の停止、または改善の収束で、次の実験の投入を止める。収束と判断した場合は根拠も記録する。
実行中の実験やjobは [ワーカーの停止・回収](../../parent-session/references/workers.md) に従って扱う。
終了時に最終testを行う合意なら、対象候補と実行条件を確認し、[最終testと採否](#最終testと採否) に従う。
候補が無い、または停止指示や残予算により実施できなかった評価は、その理由と判定できなかったことを記録する。

研究ループの子の `primary` に、最新の `state.md` と [最終報告 `report.md`](records.md#確定した知見を昇格する) を揃えるように委任する。
終了時のgroupノードは、昇格したrunまたは関連付ける既存ノードが1件以上ある場合に作り、`report.md` へリンクする。
現在のPRをdraftのまま、既に予約したworktreeで最終記録を作る初回ターンを起動する。

```bash
tl parent --parent "$research_issue" delegate \
  --child "$loop_issue" --worker primary --instruction-file "$final_brief"
```

最終記録を揃えたら、本文に `Closes #<研究ループの子>` と現HEADの実行証拠を書き、記録PRをreadyにする。
親は `primary` と全実験ワーカーの終了・回収を照合し、[記録専用マージ](../../parent-session/references/review.md#記録専用prをマージする)
で研究ループの子が `closed/completed` になったことを確認する。その上で最終報告を研究issueと掲示板に公開する。
担当の終了は [parent-sessionの全体の受入](../../parent-session/references/finish.md#全体の受入)
に従い、未達や中断の扱いと区別する。研究issueのcloseは人間が報告を確認して行う。

中断・交代後は、研究issue本文の固定条件と合意の版、記録branchの最新 `state.md`・`ledger.md`、
`tl parent --parent "$research_issue" status` を照合する。研究ループの子と取り込みの子、記録中のPR、worktree、
worker、queue jobの現状態を確認し、
結果を回収してから残予算と次の一手を更新する。既に稼働中の実験はそのまま引き継ぐ。
担当が変わる場合は [引継ぎ](../../parent-session/references/ownership.md#引継ぎ) を使う。
