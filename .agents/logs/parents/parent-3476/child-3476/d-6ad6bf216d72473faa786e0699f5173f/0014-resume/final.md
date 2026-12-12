[PR #4328](https://github.com/Motoki0705/tennis-lab/pull/4328) を最終HEAD `28aa4568a41f8b5f3d9f950902a829cfdc41c33a` で ready に更新しました。標準の人物5モデルを TensorRT FP16 に切り替え、DINO・ViTPose-H の明示選択と `people_runtime=pytorch` を用意しました。

- 独立 clone で5エンジンを生成・検査し、preflight 44件に合格しました。共有 `ckpt/tensorrt/` への配置時に、重み・ONNX・エンジンの SHA-256 を照合しました。[エンジンの記録](https://github.com/Motoki0705/tennis-lab/blob/28aa4568a41f8b5f3d9f950902a829cfdc41c33a/knowledge/runs/run-i3476-tensorrt-install-parity/engine-inventory.json)
- `clip_027` は人物モデルの上書きなしで491.95秒で完走しました。4カメラ・235フレームのシーンを読み戻し、5モデルの実行記録と使用したエンジンを照合しました。[再構成の照合記録](https://github.com/Motoki0705/tennis-lab/blob/28aa4568a41f8b5f3d9f950902a829cfdc41c33a/knowledge/runs/run-i3476-clip027-default-tensorrt/verification.json)
- 実装版の回帰テスト183件、最終HEADの push 前規約テスト370件が合格しました。最終規約テストは284.62秒でした。

PyTorch FP32 との単体照合では RTMPose-X が合格しました。RF-DETR-L は138枠すべてが対応しましたが、IoU P05 は0.96425で共通基準0.98を下回りました。固定7本での速度比較と後段の品質は未確認です。マージ後は、親からの続行指示を受けて統合版の既定とエンジン参照先を照合します。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4328,"head":"28aa4568a41f8b5f3d9f950902a829cfdc41c33a","verification":[{"status":"passed","summary":"独立cloneで5エンジンを生成しpreflight44件に合格。共有ckpt/tensorrtへの配置と重み・ONNX・planのSHA-256を照合"},{"status":"passed","summary":"clip_027の標準再構成が491.95秒で完走。4カメラ235フレームと5モデルのTensorRT FP16実行を照合"},{"status":"passed","summary":"RTMPose-XのPyTorch FP32出力照合は80 crop・1360関節で基準内"},{"status":"failed","summary":"RF-DETR-LのPyTorch FP32出力照合は138枠が全対応したが、IoU P05 0.96425で共通基準0.98に未達"},{"status":"passed","summary":"実装版の回帰テスト183件と最終HEADのpush前規約テスト370件に合格。最終規約テストは284.62秒"}]}