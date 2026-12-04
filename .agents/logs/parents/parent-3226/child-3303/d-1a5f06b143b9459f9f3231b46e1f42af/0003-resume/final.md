#3303 の HEAD `cc0211a415c2e4fc9036d73168e6d0b10214f89a` で、push前の規約テスト286件が通過しました。所要は172.52秒です。

CPU再生はDINOソースの未展開で計測前に停止しました。固定ベースと実装checkoutにGitで指定された版を展開し、DINOソース54ファイルのSHA-256と標準TensorRT経路のソース識別が前後で一致することを確認しました。

同じHEADと条件でCPU再生を再投入しました。固定7本のバイト一致と短縮幅は未確認で、PRは結果を確認してから作成します。 [#3303 の実行記録](https://github.com/Motoki0705/tennis-lab/issues/3303#issuecomment-7379792632)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T132514Z_da60a5f2ae93_i3303-fixed-seven-dino"]}}