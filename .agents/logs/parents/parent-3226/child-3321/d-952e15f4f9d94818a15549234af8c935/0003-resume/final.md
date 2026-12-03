本番の i2363 FP16 TensorRT で、バッチサイズ・行位置・相手を変えた観測336件と人物対応付けの再crop84件が、正規化後もすべてバイト一致しました。GPUジョブは437.53秒で完了しました。

固定7本の変更前後では、有効159,199行のうち `clip_022` の3行と `clip_041` の1行が変化し、最大絶対差は `1.49e-8` でした。 [比較表・engine SHA-256・実行記録](https://github.com/Motoki0705/tennis-lab/issues/3321#issuecomment-7364955371)

HEAD `ae4cad2951933d204881163356d6adce87a65505` で、両条件の追跡・選別と push 前の規約テストを起動しました。人物対応付け以降の ID・座標の比較は、追跡・選別の結果を受け取ってから進めます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T015836Z_497d0f41e3a9_i3321-replay-tracking-selection","20261203T015537Z_948311decf66_i3321-prepush"]}}