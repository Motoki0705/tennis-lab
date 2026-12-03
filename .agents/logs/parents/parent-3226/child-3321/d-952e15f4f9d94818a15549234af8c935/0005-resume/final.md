固定7本の人物対応付けで、変更前後のカメラ内トラックIDとフレーム別の割当が完全一致しました。各条件で実crop 1,963件を推論し、選手IDを割り当てた **75,667件**が一致しました。GPU 検証スクリプトの累計は、初回の準備失敗分を含め **14分13秒**です。 [クリップ別の比較と実行記録](https://github.com/Motoki0705/tennis-lab/issues/3321#issuecomment-7365819023)

HEAD `ae4cad2951933d204881163356d6adce87a65505` で、両条件の対応付け出力を使うカメラ整列・三角測量・S1配置・sceneのCPU再生を起動しました。残る受入確認は下流座標の最大差が1 mm以内であることです。確認後に ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T024416Z_255b159fe9ab_i3321-replay-scene"]}}