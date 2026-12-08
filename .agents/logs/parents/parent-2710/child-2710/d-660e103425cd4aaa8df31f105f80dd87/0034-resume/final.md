S1のSH対照ですでに13/88点が欠損し、上限4点を超えました。初めて欠けた点はSHで13点、PBRで27点、再照明で35点でした。欠損は再照明前のGS-IR描画から生じています。 [全32視点の表と代表3視点の拡大図](https://github.com/Motoki0705/tennis-lab/blob/6ed0f1c6cda88ae6b62275445d2ecf258cbf0100/knowledge/runs/run-court-weather-sun-gsir/README.md)

再照明の輝度比をA0に掛けたCPU試算は、**欠損5点、p95 0.031 px**でした。変位は基準内で、欠損は上限を1点超えました。試算のみで、本番方式の変更は親判断です。保存画像を使ったため、追加GPU時間は0です。

[#3193](https://github.com/Motoki0705/tennis-lab/pull/3193) に結果を追記しました。対象CPUテスト39件は合格しています。ローカルHEAD `6ed0f1c6cda88ae6b62275445d2ecf258cbf0100` は規約テスト完了後にpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T174622Z_8265e9a3b880_i2710-gsir-qa-diagnosis-prepush"]}}