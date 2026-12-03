試行1は両モデルともengine構築に成功し、parityは未達でした。planのSHA-256は実ファイルと照合済みです。[試行記録とplan SHA-256](https://github.com/Motoki0705/tennis-lab/blob/bf6e2cde2127e7705f554ff2a392d40577f9dbf9/knowledge/runs/run-meiji-temporal-detr-detection/TRT16.md)

| モデル | 試行1の結果 | 構築時間 / NVMLピーク増分 |
| --- | --- | ---: |
| TAQ-MOTR Mix | リセット直後のframe 250で非有限logitが再発 | 774.50秒 / 816.64 MiB |
| MeMOTR | 61フレームが有限で、IDとリセット再実行は完全一致。raw・trackともIoU P05 **0.954676**、score絶対誤差P95 **0.029488** で基準未達 | 588.21秒 / 965.07 MiB |

**最終試行2/2**を両モデルとも投入しました。試行1では参照座標がFP32領域に入る手前にFP16往復castが残っていたため、TAQはHQGを含むdecoder、MeMOTRは参照座標生成を含むtransformerをFP32に固定します。評価は同じ交差区間のframe 250–310、同じ合格基準です。

実行HEADは `bf6e2cde2127e7705f554ff2a392d40577f9dbf9` です。pytestは**15件成功、1件skip、6.34秒**で、ruff・mypy・シェル構文チェックも通過しました。pushは最終試行の結果確認後です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203804702936148826_2026-12-02T07-08-17-063851173Z_170498_i2707-trt-taq-motr-mix-fp32-trial2.job","0-8203804702342456112_2026-12-02T07-08-17-657543887Z_170600_i2707-trt-memotr-fp32-trial2.job"]}}