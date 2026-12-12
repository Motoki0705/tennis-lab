`clip_027` で、`ckpt/tensorrt/` に配置済みの CLIP-ReID・HMR2・GVHMR を PyTorch FP32 と照合するジョブを共有GPUキューに登録しました。CLIP-ReID は先行照合と同じ80 crop、HMR2・GVHMR は標準再構成で使った4人分の117フレーム系列を使用します。

3つの ONNX は、i2363 の実ファイルと全バイト比較し、PyTorch の `producer_version` にある `2.13.0` → `2.15.0` の1バイトだけが異なることを確認しました。

再開時に3モデルの判定を確認し、RF-DETR-L の IoU P05 が共通基準に未達だったことと、採用を進める親の判断を PR と knowledge に記録します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8202912103280849264_2026-12-12T15-04-56-719150735Z_1299433_i3476-installed-engine-parity.job"]},"pr":4328,"head":"28aa4568a41f8b5f3d9f950902a829cfdc41c33a","verification":[{"status":"passed","summary":"3つのONNXをi2363と全バイト比較し、producer_versionの1バイト差を確認"},{"status":"passed","summary":"clip_027の4動画のSHA-256と、標準再構成の4系列×117フレームの入力を照合"},{"status":"not_run","summary":"配置済み3エンジンのPyTorch FP32出力照合の結果待ち"}]}