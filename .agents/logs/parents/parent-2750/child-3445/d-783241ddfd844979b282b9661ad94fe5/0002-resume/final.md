M4 の A1 学習、checkpoint 再開、train 専用梱包、LSF 投入を実装しました。HEAD は `5fac01282fc6b67af22abfb773f399e0820995c4` です。

- 学習設定は言語モデルの attention・MLP に LoRA rank 16、alpha 32、dropout 0.05。視覚系は凍結し、BF16、学習率 `1e-4`、実効 batch 16、3 epoch、seed 0 で開始します。LSF は `-n 1 -W 720` で投入します。
- 関連 pytest 44件と pre-commit が通過しました。乱数の照合を強化した最終 HEAD で18件を再実行し、全件通過しました。固定 M4 processor の実例で回答 JSON とターン終端の監督ラベルを確認し、小型モデルで再開直後の loss・optimizer・scheduler・乱数状態の一致を確認しました。
- train 3,349件と映像5,354本を梱包し、アーカイブの内容が train の参照集合と一致することを確認しました。`train.tar` の SHA-256 は `362e34035cfd4d6843334f51800aa79a9fed5def00a4657a9b2706bd4f3e9d1e` です。Drive の `data/event_vlm/event-vlm-sft-v1-train-v1` へ転送中です。

Drive の照合と push 前規約テストを独立ジョブに引き渡しました。規約テストの成功後に push と draft PR 作成を行います。meiji-ia への SSH は名前解決で失敗しており、サーバーへの配置・照合、重みのハードリンク、依存導入が残っています。#3388 は OPEN で、GPU 使用は0時間です。学習・val 評価・knowledge 記録は未実施です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T153800Z_1d26b9b3a098_i3445-train-bundle","20261203T155756Z_3d0fe71eba85_i3445-prepush"]}}