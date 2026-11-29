`multiview-v5` を生成しました。2回目の実行は `verified` で終了し、21,412件のチェックサムで重複・欠損・不一致は各0件でした。全69クリップで v4 の既存 NPY 配列がバイト単位で一致しました。全21,413ファイルのうち、21,201件がハードリンク共有、212件が新規です。

- `manifest.json` SHA-256 `7de43b926dd1a06b503bef4499586aa952933151bf8f39eaf727d703e4c6f304`
- `SHA256SUMS` SHA-256 `c7da195e265a3d403e3fea3b6e95c48962b4cc3483b6f68093472427e35f9e39`

275件の `accepted` と1件の `mixed_track`、47/11/11 の split を確認しました。`MeijiBenchmark.load` で69件の台帳を読み込み、`clip_062/p0` がフレーム271で `player_04` から `player_02` に切り替わることを確認しました。全69件の `MeijiBenchmark.scene` と `Annotations.from_scene` の検証を起動済みです。結果を受領してから ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T001326Z_4e04e3ddf0ce_meiji-v5-readback"]}}