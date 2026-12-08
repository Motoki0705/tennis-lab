KNNとBVHのwheelがビルドでき、両方にネイティブの `sm_120` を確認しました。rasterizerで報告された固定幅整数型の未定義は、該当ヘッダーに `<cstdint>` を追加して修正しました。 [R3DG forkの固定commit `1748452ecc1d159c0c29587d92a0d6177748ccb3`](https://github.com/Motoki0705/Relightable3DGaussian/commit/1748452ecc1d159c0c29587d92a0d6177748ccb3)

実際のB00入力をforkのローダーで読み、撮影429／62の分割、疎点217,407点、smoke用4枚の完全なKとCPU上のRGBを確認しました。tennis-labのHEADは `25c15b9f222ed5ee9f0f312bd85a0d3ee4a34f46` です。直前のprepushは113件通過し、pytest入口から23.36秒でした。

修正版ビルドと現HEADのprepushは共有資源の空き待ちです。GPU消費は **0時間** で、draft PRは作成前です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T013939Z_4ebfcac80f8a_i2710-r3dg-cu130-build-r3","20261202T014001Z_f1cf91a677cd_i2710-r3dg-prepush-build-r3"]}}