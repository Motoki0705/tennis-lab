初回の GPU ジョブは、事前確認で DINO サブモジュールの初期化が漏れていたため、CLIP 推論前に終了値1で停止しました。DINO を固定版で初期化し、同じ HEAD `ae4cad2951933d204881163356d6adce87a65505` と固定7本の入力で再投入しました。 [子issueの実行記録](https://github.com/Motoki0705/tennis-lab/issues/3321#issuecomment-7364711386)

GPU のバイト比較、下流の ID・座標比較、push 前の規約テストは未完了です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203737648742646365_2026-12-03T01-45-51-257353634Z_163979_i3321-clip-normalization-v2.job"]}}