LSF 4315 は、別プロセスによる GPU 使用が15分続き、学習開始前に `gpu_busy` で終了しました。再開点は Drive で照合済みの **R14・step 448** です。 [PR #4468](https://github.com/Motoki0705/tennis-lab/pull/4468)

GPU の空きを3回連続で確認した後、同じコミットと checkpoint から排他ジョブを一度投入する監視を登録しました。新しい LSF ID と再開直後の KL は結果待ちです。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261213T142725Z_b21fa1c7994c_grpo-4451-retry-after-gpu-idle"]},"pr":4468,"head":"9fd5d52b5867532a4f3bbb746091a2ef58bcb69d","verification":[{"status":"passed","summary":"LSF 4315は学習開始前に終了値75のgpu_busyで終端。再開点はDrive照合済みのR14・step 448"},{"status":"not_run","summary":"GPUの空きを確認して一度だけ再投入する独立ジョブを登録。再開直後のKLと学習結果は待機中"}]}