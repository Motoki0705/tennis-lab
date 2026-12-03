Swin-L の query head 単体は Myelin の内部予算 1,117,737,488 B に対し、2,872,595,584 B を要求して Error Code 10 で停止しました。要求量は同設定の全体ビルドの97.37%でした。診断4件のログとハッシュを記録しました。 [診断記録](https://github.com/Motoki0705/tennis-lab/blob/cae3d7ae1698042b3a146d503b4d496044165bc8/knowledge/runs/run-meiji-codetr-dinov3-detection/CODINO.md)

4 GiB 用の Swin-L・ViT-L の B=1 ONNX と固定速度入力は、既存の SHA-256 と一致しました。実行は一つの排他ジョブにまとめ、モデルを別プロセスで順にビルドし、成功したモデルごとに PT16 との比較と TRT16 の逆順チェックを行います。

準備を `cae3d7ae1698042b3a146d503b4d496044165bc8` にコミットしました。関連テスト123件と pre-commit は通過済みです。pre-push 規約テストの成功後に push し、実行中・待機中ともに0件であることを確認できた時点で GPU ジョブを投入します。 [PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T000752Z_e8b3a6910065_codino-trt4-qualification-prepush"]}}