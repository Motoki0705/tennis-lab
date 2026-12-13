# 親 #4447 からの補足（Issue にない文脈）

## RL readiness 評価器（#4327、main にマージ済み）
- 入口は `python -m src.tasks.event_vlm.rl_readiness`。meiji-ia では `rl_readiness/meiji_ia.sh` を使う。生成条件 v1 は `rl_readiness/profile.py`（出力上限 1024 tok、2問同時投入が既定）。固定 pilot の質問 ID は `val_manifest.json`。
- #4370 での epoch-03 の pilot（v1、1024 tok）の実測：生成 1,502 秒、entropy 997 秒、生成 579万 token、打ち切り率 56.6%（knowledge 000058、グループは 000059）。5120 tok では時間が数倍になる見込み。
- 4問同時投入を不採用にした根拠は、seed 1つでの観測にすぎない（#4407 のレビューで minor 指摘）。投入数を変えるなら、その旨を記録して判断する。

## #4018 の val 評価
- 既存の `evaluation run --enable-thinking` の既定（presence_penalty 1.5、T=1.0、65,536 tok）は、RL 後のポリシーを壊すことが #4018 で分かった。#4018 は presence_penalty 0、出力上限 1024 tok で、Greedy（LSF 4252）、T=0.7・n=8（LSF 4262）、n=16（LSF 4287）を測った（knowledge 000049〜000051）。今回は出力上限だけを 5120 tok にした同じ条件で測る。

## 入力と運用
- 混合 SFT epoch-03 の統合重みは、meiji-ia の `[local path]` 配下の `preparation/mixed-3696/merged/epoch-03`。val の入力は #4370 と同じものを使う。
- meiji-ia のログインシェルは tcsh なので、bash を明示する。公開記録にはユーザー名を書かず `$USER` と書く。
- RL 学習（#4451）も meiji-ia の GPU を使う。LSF の順番待ちでよい。
