# 方針変更: C1はGPUを使わずに計測する

前のターンの指示（共有queueへのGPU jobの投入）は撤回する。人間の方針変更を受けて、親がターンを止めた。GPU jobが未投入であることは、親が確認済み。

担当子issue #3228 の本文とタイトルを書き換えた。いまの本文を読み直し、それを正本として進める。親 #3226 の合意事項にも、変更の原文がある。worktreeに作りかけの `knowledge/runs/run-i3228-scene-timing/` があれば、再利用してよい。

## 要点

- **GPUは一切使わない。** 共有training queueには投入しない。全実行で `CUDA_VISIBLE_DEVICES=` とし、CUDAの初期化がないことを記録する。
- **GPU時間は、既存の記録から概算する。**
  - 主な出典: #2336（画像系3モデル）・#2335（CLIP-ReID）・#2355（GVHMR）の同期付き中央値とnsysのkernel時間
  - 作業量: i2363の `progress.json`・`recording.json` の実batch shapeと、保存済み成果物の件数
  - 照合: i2363の同期付き代表クリップ（`clip_037`、qualification-v2）
- **CPU時間は、CPUだけで実測する。** 入力は、i2363の `i2363-all-v1` などの保存済み中間成果物。
  - 場所: `[local path]`
  - 多視点経路の入力: #3113 の作業store（`.worktree-outputs/parent-2882-issue-3113-primary/`）
  - どちらも読み取り専用で使い、書き込まない。
- 長い処理は `tl parent-local-jobs start` で起動し、job IDを `waiting` の `local` として宣言する。待つために、`sleep` や照会のループは使わない。
- 現行mainの実装で保存済み入力が読めない、などの理由で、本文の計画どおりに進められない場合は、理由と代案を添えて `needs_parent` で返す。範囲を自分で広げない。

## 最終の成果

- 本文の「4. 記録」と受入条件5件を満たすknowledgeのrunノードを作る。
- それを記録専用PR（`Closes #3228`）にする。
- 最終報告に、次を含める。
  - 順位表の要点
  - 隠しきれないCPU処理と、必要な倍率
  - 実装の子の分割案
