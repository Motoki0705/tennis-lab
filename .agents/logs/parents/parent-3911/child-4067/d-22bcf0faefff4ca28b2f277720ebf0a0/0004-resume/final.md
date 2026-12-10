[PR #4081](https://github.com/Motoki0705/tennis-lab/pull/4081) の HEAD `2d70cae3bddc4b45d249bfcccc1a60cb707f678b` で GPU 検証を再開しました。初回診断は旧拡張名 `vllm._C` の import で終了値1でした。vLLM 0.34.0 の CUDA 拡張に切り替え、CPU 上で import と CUDA 演算の登録を確認しました。

#4068 が照合・配置した `m2-base` を使い、BF16 の CUDA 診断、`127.0.0.1:30108` での起動、600秒での停止、停止後の GPU 使用量を確認する排他ジョブを登録しました。[PR の検証記録](https://github.com/Motoki0705/tennis-lab/pull/4081#issuecomment-7556954853)

同じ HEAD で push 前の規約テスト278件と、CPU 上の golden 入力20件の token 照合は通過済みです。再開後は停止と GPU 解放のログを確認し、実配信の golden 照合と val 64件の比較へ進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203168535840439794_2026-12-09T15-51-04-159560205Z_2012830_i4067-m2-base-cu130-ttl.job"]},"pr":4081,"head":"2d70cae3bddc4b45d249bfcccc1a60cb707f678b","verification":[{"status":"failed","summary":"初回の Blackwell 診断は旧拡張名の import で終了値1"},{"status":"passed","summary":"現行の CUDA 拡張の import と CUDA 演算登録を CPU 上で確認"},{"status":"passed","summary":"対象HEADで push 前の規約テスト278件と CPU 上の golden 入力20件の token 照合に合格"},{"status":"not_run","summary":"修正後の CUDA 診断、M2 のループバック起動、時間切れ停止と GPU 解放は排他ジョブの結果待ち"}]}