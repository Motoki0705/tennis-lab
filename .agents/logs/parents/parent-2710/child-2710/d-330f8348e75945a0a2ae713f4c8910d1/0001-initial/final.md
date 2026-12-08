S2の実装とCPU検証を終えました。固定COLMAP分割と完全なK、材質学習中の幾何固定、同一段階からの再開、64方向visibilityの分割処理、太陽円盤の線形合成を実装しました。フォークの固定commitは [`d09137a27f43f17383182310629adc572143e1fd`](https://github.com/Motoki0705/Relightable3DGaussian/commit/d09137a27f43f17383182310629adc572143e1fd) です。

tennis-lab側のHEADは `7a38e5a2d55a1e9b7c94aaf00052d119a1ac40c9` です。CPUテストは新規4件を含む8件が4.35秒で通過し、ruff・mypyも通過しました。凍結入力から撮影4枚・描画4視点のsmoke用リクエストと、撮影429枚・校正32視点のリクエストを作成しました。 [実行手順](https://github.com/Motoki0705/tennis-lab/blob/7a38e5a2d55a1e9b7c94aaf00052d119a1ac40c9/knowledge/runs/run-court-weather-sun-r3dg/README.md)

CUDA wheelは依存の取得中で、prepushは共有CPU枠の空きを待っています。GPU消費は **0時間** です。ビルド成功後に小規模GPU試験を投入し、prepush成功後に指定baseへdraft PRを作成します。S2の所要時間とピークVRAMは実測待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T005213Z_68d72906ed94_i2710-r3dg-cu130-build","20261202T010857Z_9b843ae2903b_i2710-r3dg-prepush"]}}