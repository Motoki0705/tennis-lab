`clip_027` で、標準再構成と同じ SHA-256 の配置済みエンジンを PyTorch FP32 と照合し、3モデルとも共通基準に適合しました。

| モデル | 主な結果 |
| --- | --- |
| CLIP-ReID | 80 crop の特徴 cosine P05 は 0.9999877 |
| HMR2 | 同じ FP32 GVHMR に特徴を渡したときの関節差 P95 は 4.05 mm |
| GVHMR | 同じ保存済み入力での関節差 P95 は 8.54 mm |

[照合結果と再現資料](https://github.com/Motoki0705/tennis-lab/blob/469472393fca302e7ed88468ddc17036b75327de/knowledge/nodes/tennis_scene/000247-run-i3476-installed-engine-parity.md) に、i2363 との ONNX 差分が `producer_version` の1バイトだけだったことも記録しました。RF-DETR-L の IoU P05 は共通基準 0.98 に対して 0.96425 で、採用を進める親の判断と根拠を追記しました。

記録をコミットし、push 前規約テストを独立ジョブで起動しました。成功後に PR #4328 へ push し、本文を更新します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T151759Z_574f677c1777_i3476-installed-engine-evidence-prepush"]},"pr":4328,"head":"469472393fca302e7ed88468ddc17036b75327de","verification":[{"status":"passed","summary":"28aa4568a41f8b5f3d9f950902a829cfdc41c33aで配置済みCLIP-ReID・HMR2・GVHMRのFP32照合が3件合格、230.32秒"},{"status":"passed","summary":"共通基準の単体テスト5件、knowledge 961ノードと554再現入口、再現入口の固定入力検査が合格"},{"status":"failed","summary":"RF-DETR-LのIoU P05は0.96425で共通基準0.98未達、親の採用継続判断を記録"},{"status":"not_run","summary":"469472393fca302e7ed88468ddc17036b75327deのpush前規約テストは結果待ち"}]}