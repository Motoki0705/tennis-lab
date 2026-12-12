[PR #4328](https://github.com/Motoki0705/tennis-lab/pull/4328) に照合結果を push し、本文を更新しました。HEAD は `469472393fca302e7ed88468ddc17036b75327de` です。push 前規約テストは370件合格し、349.22秒で完了しました。

`clip_027` の標準再構成で使った配置済みエンジンを PyTorch FP32 と照合し、3モデルとも共通基準を満たしました。

| モデル | 結果 |
| --- | --- |
| CLIP-ReID | 80 crop の特徴 cosine P05 は 0.99998771、相対 L2 P95 は 0.004958 |
| HMR2 | 同じ FP32 GVHMR に特徴を渡した場合の関節差 P95 は 4.054 mm、回転差 P95 は 0.190° |
| GVHMR | 同じ保存済み入力での関節差 P95 は 8.543 mm、回転差 P95 は 0.112° |

i2363 との ONNX 差分は、3モデルとも PyTorch の `producer_version` にある1バイトだけでした。照合には今回配置した plan を使用しました。 [照合結果と再現手順](https://github.com/Motoki0705/tennis-lab/blob/469472393fca302e7ed88468ddc17036b75327de/knowledge/nodes/tennis_scene/000247-run-i3476-installed-engine-parity.md)

RF-DETR-L の IoU P05 は 0.96425 で共通基準 0.98 に未達でした。先行試験と今回の138枠すべての対応を根拠に採用を進める、という親の判断を記録しました。固定7本の速度・後段品質の比較と先読み・非同期転送は切替後の残作業です。 [RF-DETR-L の判定と採用根拠](https://github.com/Motoki0705/tennis-lab/blob/469472393fca302e7ed88468ddc17036b75327de/knowledge/nodes/tennis_scene/000245-run-i3476-tensorrt-install-parity.md)

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4328,"head":"469472393fca302e7ed88468ddc17036b75327de","verification":[{"status":"passed","summary":"28aa4568a41f8b5f3d9f950902a829cfdc41c33aで配置済みCLIP-ReID・HMR2・GVHMRのPyTorch FP32照合が全3件合格、230.32秒"},{"status":"passed","summary":"469472393fca302e7ed88468ddc17036b75327deでpush前規約テスト370件合格、349.22秒。PRのHEADと本文を確認"},{"status":"failed","summary":"RF-DETR-LのIoU P05は0.96425で共通基準0.98に未達。親の採用継続判断と根拠をPRとknowledgeに記録"}]}