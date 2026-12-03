固定7本・28カメラで、追跡ID **451件**、検出行の割当 **157,589件**、選別後のグループID **123件**が変更前後で完全一致しました。HEAD `ae4cad2951933d204881163356d6adce87a65505` の push 前規約テストも **99件成功**（253.48秒）しました。 [クリップ別の結果と実行記録](https://github.com/Motoki0705/tennis-lab/issues/3321#issuecomment-7365262040)

両条件の選別結果を入力に、本番 TensorRT で人物対応付けの再cropを実行するジョブを投入しました。整列・三角測量・S1配置・sceneの比較は、この結果を受け取ってから行います。S1配置では、身体復元への入力が保存済み入力と一致したことを確認してから、保存済みGVHMR出力を使います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203736082389673673_2026-12-03T02-11-57-610326326Z_291673_i3321-clip-association-replay-v1.job"]}}