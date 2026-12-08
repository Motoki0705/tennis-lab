S1の正式32視点QAは、**交点の欠損基準で不合格**でした。全32枚を描画し、対応した48点の変位p95は1.129 pxで、基準の2 px以内でした。88点中40点が欠損し、上限4点を超えました。 [視点別の結果と実行証拠](https://github.com/Motoki0705/tennis-lab/blob/c33cf103c0e33933a5ff7f9363418122ec493278/knowledge/runs/run-court-weather-sun-gsir/appearance-qa-evidence.json)

学習用の生成4件はQAの入口照合で停止しました。編集JPEGは0件で、S1は未公開です。今回までの累計は2.169 GPU時間です。追加のGPU投入は、QA未達への対応が決まるまで保留です。

[#3193](https://github.com/Motoki0705/tennis-lab/pull/3193) に結果を追記しました。対象CPUテスト37件は合格しています。ローカルHEAD `c33cf103c0e33933a5ff7f9363418122ec493278` は規約テスト完了後にpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T173147Z_f2e171f762a2_i2710-gsir-formal-qa-prepush"]}}