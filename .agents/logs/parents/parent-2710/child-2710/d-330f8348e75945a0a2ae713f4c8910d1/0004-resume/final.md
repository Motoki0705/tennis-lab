CUDA 13でKNN・BVH・rasterizerのwheelをビルドし、3本のimportとネイティブ `sm_120` を確認しました。ヘッドレスCLIも起動でき、wheelとlockのSHA-256を記録しました。 [R3DG forkの固定commit `d4ac220d4b7fce20d617a5d82c736937e0096a68`](https://github.com/Motoki0705/Relightable3DGaussian/commit/d4ac220d4b7fce20d617a5d82c736937e0096a68)

[Draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) を指定baseへ作成しました。PRのHEAD `25c15b9f222ed5ee9f0f312bd85a0d3ee4a34f46` はprepush 113件通過、23.75秒です。ビルド検証記録を含むローカルHEAD `1184e08724c664c527cb13b02dc8344994895df3` はGPU結果と合わせて反映します。

柱と薄い遮蔽物の影、BRDFの勾配、checkpoint復元を確認するfixtureを共有GPU queueへ登録しました。投入時点でS2のGPU消費は **0時間** です。B00の費用とピークVRAMは実測待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203823813468814225_2026-12-02T01-49-46-531185774Z_2238968_i2710-r3dg-fixture-v1.job"]}}