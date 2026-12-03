primaryの `b4948eb4af89c41141f5f4560078ecf555f656f1` をassetsブランチに取り込み、診断コードを `80d1fbf9746371f60ddb505d596d5797a22d0849` にコミットしました。GPU診断2件を共有queueに投入しました。各モデルのFP32修正試行は **0/2回** です。

- **TAQ-MOTR Mix**は既存planで `004/cam3` の元フレーム250–310を再生し、最初に非有限logitが出るフレームとNaN・正負Infの件数を記録します。上限は25分です。
- **MeMOTR**は同じ区間の250、282、308を比較します。既存traceでは308の公式track score差が最大で、絶対差は **0.04129** でした。上限は20分です。
- 診断用planは演算と精度を維持したまま中間出力を追加します。既存planと診断用planの最終出力も照合し、同一の入力状態でPyTorch FP32・PT16との差を測ります。[診断手順](https://github.com/Motoki0705/tennis-lab/blob/80d1fbf9746371f60ddb505d596d5797a22d0849/knowledge/runs/run-meiji-temporal-detr-detection/TRT16.md)

CPUでは既存planと入力動画のSHA-256、両モデルの観測点とPyTorchモジュールの対応を確認しました。対象pytestは **14件成功、1件skip、6.87秒**。ruff・mypy・shell構文チェックも通過しました。原因層、修正後のparity、pushは診断結果の受領後に扱います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203808422568483756_2026-12-02T06-06-17-431516243Z_3689927_i2707-trt-taq-motr-mix-diagnosis.job","0-8203808422162269921_2026-12-02T06-06-17-837730078Z_3690133_i2707-trt-memotr-diagnosis.job"]}}