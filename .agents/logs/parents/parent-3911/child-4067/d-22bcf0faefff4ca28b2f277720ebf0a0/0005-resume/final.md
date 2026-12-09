RTX 5060 Ti で vLLM 0.34.0・PyTorch 2.14.0+cu130 の BF16 行列積と融合演算が通過しました。

M2 は起動前の重み照合で停止しました。検証用の評価モジュールを #4068 の登録簿と同じ版に揃え、SHA-256 の一致時に通過し、不一致時に拒否することを CPU 上で確認しました。[PR #4081 の検証記録](https://github.com/Motoki0705/tennis-lab/pull/4081#issuecomment-7557060131)

`m2-base` の再試行を排他ジョブに登録しました。再開後は `127.0.0.1` での待受、600秒での停止、GPU 解放をログで確認します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203168307732281514_2026-12-09T15-54-52-267718485Z_2017058_i4067-m2-base-cu130-ttl-v2.job"]},"pr":4081,"head":"2d70cae3bddc4b45d249bfcccc1a60cb707f678b","verification":[{"status":"passed","summary":"RTX 5060 TiでCUDA 13.0のBF16行列積とvLLM融合演算が通過"},{"status":"failed","summary":"初回のM2起動は作業用の評価モジュールと登録簿の版違いで、待受前に終了値1"},{"status":"passed","summary":"固定版でエンジンのSHA-256検証と実データを使ったgateway初期化が通過"},{"status":"not_run","summary":"M2の待受、時間切れ停止、GPU解放は再試行ジョブの結果待ち"}]}