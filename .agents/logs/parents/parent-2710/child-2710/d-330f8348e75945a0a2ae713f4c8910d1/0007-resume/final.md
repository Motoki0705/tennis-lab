B00は217,407 Gaussiansで幾何学習2更新まで進み、2更新目は0.182秒でした。再開時に学習率のNumPy型が厳格なcheckpoint読込に拒否されたため、保存時にPythonの`float`へ変換するよう修正しました。既存checkpointを修復し、学習率の値、全テンソル、optimizer、乱数状態が一致することをCPUで確認しました。 [R3DG fork `6e0ea156eb206065c9b8885d254c53ab7062f84f`](https://github.com/Motoki0705/Relightable3DGaussian/commit/6e0ea156eb206065c9b8885d254c53ab7062f84f)

修復したcheckpointからB00を再登録しました。累計queue占有は **120.19秒（0.0334 GPU時間）** です。64方向visibility、材質分解、4視点描画は再試験の結果待ちです。

[Draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) のHEADは `d0405bbab0d49c51ed5a8e477a1eb499cf162925` です。修正を含むローカルHEAD `f1e0723f3cc448b03bd803a5811c3e2827ec49af` のprepushは、共有CPU枠の待機中に打ち切りました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203809909501982364_2026-12-02T05-41-30-498017635Z_3417650_i2710-r3dg-b00-smoke-v2.job"]}}