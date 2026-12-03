標準の1・4ワーカーは両方とも正常終了しました。初回jobは、実行ごとに生成される `output_directory` の違いで比較用スクリプトが停止しました。公開識別は一致しており、完了済みの標準2実行を再利用しました。

`clip_027`・`clip_037` はそれぞれ39ノード、307成分配列、33シーン配列を照合しました。指定のsolver計時値だけを正規化すると、artifact ID・execution key・エクスポートが一致しました。ViTPose・CLIP-ReID・HMR2では実バッチの組が変わっていました。標準のwallは978.74秒から908.71秒、ピークRSSは4.60 GiBから5.09 GiBでした。 [比較結果と計測記録](https://github.com/Motoki0705/tennis-lab/issues/3300#issuecomment-7369393432)

同じHEAD `bf3a4c06000b0926d03ff52769d4b2ba838100d4` で、残る多視点の1・4ワーカー比較を登録しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203722260220253974_2026-12-03T06-02-19-779746025Z_1917749_i3300-multiview-cold-parity-v2.job"]}}