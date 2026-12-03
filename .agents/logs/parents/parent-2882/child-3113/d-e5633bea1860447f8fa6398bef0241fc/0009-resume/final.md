CPU 配置の計画作成時に TensorRT が CUDA を要求していた問題を修正しました。CUDA を無効にした `clip_062` で、先行計算済みの HMR2・GVHMR の実行キーが一致し、配置を CPU で実行する計画になることを確認しました。

修正 HEAD `72a0f950539b0a72e19f47c0f42c1a3a203bc5b1` で、追加回帰1件を含む関連62件と pre-commit が通過しました。全69本の CPU 配置・組立・再検証と、修正後の push 前規約テストを起動しました。結果確認後に push と ready 化へ進みます。[draft PR #3156](https://github.com/Motoki0705/tennis-lab/pull/3156)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T181300Z_1d3ea67484d2_i3113-v6-full-cpu-verification","20261201T181303Z_b71e2fc5905c_i3113-prepush-offline-place"]}}