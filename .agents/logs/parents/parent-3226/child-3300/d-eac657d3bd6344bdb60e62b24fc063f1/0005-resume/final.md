固定7クリップの実入力を使うTensorRTバッチ不変性試験を、共有GPU queueに `--resource all --issue 3300 --provider codex` で登録しました。実行上限は終了猶予込みで29分18秒です。[試験条件と登録記録](https://github.com/Motoki0705/tennis-lab/issues/3300#issuecomment-7363718648)

i2363と同じ5つのengineで、同一サンプルのTensorRT入力、raw出力、後処理後の配列を比較します。DINOの本番はB=1のため、実行順を変えた単一行を比較します。比較コードのCPUスモーク試験は通過し、本番GPUの結果は待機中です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203740790781299429_2026-12-03T00-53-29-218700570Z_3995967_i3300-trt-batch-invariance-v1.job"]}}