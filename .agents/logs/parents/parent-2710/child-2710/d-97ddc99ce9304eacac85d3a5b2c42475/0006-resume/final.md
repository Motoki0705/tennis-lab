A0の100更新計測を完了し、checkpointの `global_step=100`、学習800 draw、検証256枚の順序を照合しました。RTX 5060 Tiで定常 **1.102秒/更新**、CUDAピークは割当10.54 GiB・予約11.17 GiB、checkpointは書込5.17秒・CPU読込3.63秒でした。

実画像の全件処理はval約433秒、test約424秒の見積もりです。起動・入力再検証・checkpointを含め、**共通U=1,200、warmup 120、最終更新でvalidationとcheckpointを各1回**なら、5条件で約5.28時間、最遅の計測ブロックを当てはめると約5.70時間です。H後処理と定性出力の時間は未計測です。[計測記録と費用計算](https://github.com/Motoki0705/tennis-lab/blob/2c8f85a9e6db8d765c8c9bb2fe777e9b7b9e3701/knowledge/nodes/court_detection/000085-run-court-weather-sun-a0-speed-20261202.md)

結果と本番コマンド案を `2c8f85a9e6db8d765c8c9bb2fe777e9b7b9e3701` にコミットしました。knowledge検証はエラー0件で、push前検査の結果を受け取ってから [PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188) に反映します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T175942Z_8640d8db64df_court-weather-sun-prepush-results"]}}