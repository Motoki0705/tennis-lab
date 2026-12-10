S2のGPU fixtureが通過しました。950 Gaussiansで柱と薄い遮蔽物のvisibility、非中心のK、BRDF勾配、材質学習の再開を確認しました。柱影は両方向で **1.065〜1.075 m**、BRDF描画のchunk有無による最大差は **0** でした。

再試験のqueue占有は47.07秒、ピークはCUDAデバイス使用量1.248 GiB、`nvidia-smi` 293 MiBでした。初回失敗を含む累計は **68.48秒（0.0190 GPU時間）** です。B00の撮影4枚・合成4視点の試験を登録しました。

[Draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) に結果を追記しました。PRのHEAD `d0405bbab0d49c51ed5a8e477a1eb499cf162925` はCI通過済みです。結果ファイルを加えたローカルHEAD `9ead962eaebb5be05f4220a6c96fb4d8b7ff50fa` は、共有CPU枠が空いてからprepushを通して反映します。B00の費用は計測待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203810126950336494_2026-12-02T05-37-53-049663505Z_3377304_i2710-r3dg-b00-smoke-v1.job"]}}