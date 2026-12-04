初回ジョブは、DINOサブモジュールが未初期化だったため計測前に終了値1で停止しました。指定worktreeに固定版 `d84a491d41898b3befd8294d1cf2614661fc0953` を展開し、固定main `9559f189c56b2fbb9f225bcf1bc1abf30b6c6625` のまま再投入しました。

事前確認では、`clip_022` の5配列が #3303 の記録とバイト一致し、`clip_027` のキャッシュ検証用入力参照7件も一致しました。CUDA初期化はありませんでした。変更前の時間差とstore生成は再投入ジョブの結果待ちです。実装・PR作成は未着手です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T173928Z_b5330d2d2ef4_i3450-recorder-before-dino"]}}