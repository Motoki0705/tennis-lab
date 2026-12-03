固定main `9559f189c56b2fbb9f225bcf1bc1abf30b6c6625` で変更前のCPU計測を登録しました。ジョブは共有CPU枠の空き待ちです。

`clip_022` の816〜863フレームを、既定0.5秒の記録あり・なしで順番を入れ替えて各4回測ります。採取時間の内訳と #3303 の5配列との一致を確認し、キャッシュ再利用試験用に `clip_027` のstoreも生成します。

#3438 は `inference_recording.py` と `source_identity.py` を変更しています。計測結果を受けて方式を選び、共通ファイルの変更が必要になった時点で取り込み順を親に返します。実装・PR作成は未着手です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T163352Z_642857dc618b_i3450-recorder-before"]}}