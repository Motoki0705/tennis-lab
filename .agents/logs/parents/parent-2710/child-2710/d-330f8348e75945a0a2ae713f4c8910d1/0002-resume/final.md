CUDA 13のBVHビルドエラーを修正しました。AABBの集約処理に戻り値型を明示しました。初回に作成できたKNN wheelには、`cuobjdump`でネイティブの`sm_120`を確認しました。 [R3DG forkの固定commit `4ddbbe80bd43513eb2a988f3da3b0317c5f5cae3`](https://github.com/Motoki0705/Relightable3DGaussian/commit/4ddbbe80bd43513eb2a988f3da3b0317c5f5cae3)

tennis-labのHEADは `3e0f70ef37be347a3dfbd2fbd63ece582c697bcf` です。修正前のprepushは113件通過し、pytest入口から25.94秒でした。修正後のビルドとprepushは共有CPU枠の空き待ちです。GPU消費は **0時間** で、draft PRは作成前です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T013310Z_fae2860f44c6_i2710-r3dg-cu130-build-r2","20261202T013333Z_db719bed6b5c_i2710-r3dg-prepush-build-r2"]}}