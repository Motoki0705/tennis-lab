独立 clone で5モデルの TensorRT FP16 エンジンを生成・検査し、preflight 44件が合格しました。RTX 5060 Ti と TensorRT 10.14.1.48.post1 で作成したバンドルの重み・ONNX・エンジンの SHA-256 を記録しました。[エンジン照合記録](https://github.com/Motoki0705/tennis-lab/blob/622cdb14215d4a7bb47b03d52115f2d26279427d/outputs/i3476-tensorrt-install/engine-inventory.json)

PyTorch FP32 との照合では、RTMPose-X が80 cropで合格しました。RF-DETR-L は138枠すべてが対応しましたが、IoU P05 は0.96425で共通基準の0.98を下回りました。先行検証の0.96201に近い結果です。[PR #4328](https://github.com/Motoki0705/tennis-lab/pull/4328)

`clip_027` の標準再構成を、人物モデルの上書きなしで共有GPUキューに登録しました。完走結果と RF-DETR-L の照合結果を合わせて、親の受入判断に返します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8202914338337775636_2026-12-12T14-27-41-662224363Z_1080712_i3476-clip027-default-tensorrt.job"]},"pr":4328,"head":"622cdb14215d4a7bb47b03d52115f2d26279427d","verification":[{"status":"passed","summary":"独立cloneのscene導入で5エンジンを生成・検査し、preflight44件に合格"},{"status":"passed","summary":"RTMPose-Xは80 crop・1360関節のPyTorch FP32出力照合に合格"},{"status":"failed","summary":"RF-DETR-Lは20画像の138枠が全対応したが、IoU P05 0.96425が共通基準0.98に未達"},{"status":"not_run","summary":"clip_027のTensorRT FP16既定での標準再構成はGPUジョブの結果待ち"}]}