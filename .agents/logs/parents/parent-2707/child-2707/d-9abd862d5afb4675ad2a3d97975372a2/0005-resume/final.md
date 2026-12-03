診断結果を記録し、両モデルの**FP32修正試行1/2**を共有queueに投入しました。実行HEADは `7ce74a6be8007facec99932fdc2d193d673810fd` です。

- **TAQ-MOTR Mix**は、既存planのリセット直後のframe 250で有効logit **200件すべてがNaN**でした。decoder第1層の検出queryで既にNaNが出ています。観測点付きplanでは再現せず、最初に異常を出した演算は未特定です。試行1ではdecoder第1層をFP32に固定しました。
- **MeMOTR**は、frame 308の最初のencoder MSDA出力で、観測点付きTRT16とPT16の絶対差P95が **0.00992**、PT32とPT16の差が **0.00218** でした。サンプリング前の座標・重み計算にFP16への往復castがあり、試行1ではencoderの6 MSDA層の投影と層内の型境界をFP32に固定しました。[診断と試行条件](https://github.com/Motoki0705/tennis-lab/blob/7ce74a6be8007facec99932fdc2d193d673810fd/knowledge/runs/run-meiji-temporal-detr-detection/TRT16.md)

CPUで型境界とONNXの妥当性を検証し、pytestは**15件成功、1件skip、6.14秒**でした。ruff・mypy・シェル構文チェックも通過しました。次は `004/cam3` のframe 250–310で、修正planが既存のBBox・score・ID・状態・リセット基準を満たすか確認します。pushは結果確認後です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203806699251663294_2026-12-02T06-35-00-748336705Z_4057555_i2707-trt-taq-motr-mix-fp32-trial1.job","0-8203806698905376945_2026-12-02T06-35-01-094623054Z_4057628_i2707-trt-memotr-fp32-trial1.job"]}}