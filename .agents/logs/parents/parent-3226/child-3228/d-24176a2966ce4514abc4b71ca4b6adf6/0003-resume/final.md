7クリップのCPU計測と全69クリップの選手ID連結を、1本のローカルjobに登録しました。現在は共有CPU・RAMの空き待ちです。三角測量は各クリップ全体を計測します。

`player_association` は本番と同じcrop再抽出経路を使い、CLIP-ReIDだけを同じチェックポイントのPyTorch CPU FP32に差し替えます。16 cropの試行で、CUDA初期化なしに推論と時間の差し引きを確認しました。関連21テストが通過しています。

隠蔽の判定に使うGPU時間は7本で **2,759秒**、記録spanで見た感度は **3,030秒**です。CPU実測を受領後、前後処理の計測、関数プロファイル、並列性とDAGの評価を進めます。 [計測手順と概算](https://github.com/Motoki0705/tennis-lab/blob/cbc176248584d65c7043148f3409912bb669f09a/knowledge/runs/run-i3228-scene-timing/README.md)

ローカルHEADは `cbc176248584d65c7043148f3409912bb669f09a`。PRは計測結果が揃ってから作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T015300Z_4df9ed3201bf_i3228-cpu-nodes"]}}