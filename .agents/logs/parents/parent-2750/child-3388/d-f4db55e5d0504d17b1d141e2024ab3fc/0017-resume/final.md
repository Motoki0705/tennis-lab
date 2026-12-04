M4 非思考モードは本番前の関門を通過しませんでした。meiji-ia の LSF 3482 では、停止トークンで終了したのは **51/64件（79.69%）** で、基準は95%です。残り13件はすべて Web 由来で、映像の説明を書いている途中で128トークンの上限に達しました。

> Based on the video frames provided, here is the analysis of the event at approximately 0.984317 seconds … 2. Determine the Shot Type

停止した51件はコードフェンス付き JSON でした。厳格採点では64件すべてが `parse_error` で、再採点も一致しました。vLLM の BF16 実行はピーク80,483 MiB、準備・推論込みで0.399件/秒でした。保存先、SHA-256、由来別の停止件数を記録しました。[#3388 の M4 検証記録](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7379752208)

HEAD は `e4c5456bc2825d557257f10fb37767678a837ea4` です。M4 の本番と思考モードは保留です。非思考モードの生成上限を引き上げ、同じ64件で再検証してよいか、親の判断が必要です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}