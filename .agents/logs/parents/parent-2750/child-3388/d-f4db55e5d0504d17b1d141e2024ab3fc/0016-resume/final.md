HEAD `e4c5456bc2825d557257f10fb37767678a837ea4` で M1〜M3 の val 全848件を評価しました。全件が停止トークンで終了し、3モデルとも再採点が保存済み指標と一致しました。Drive から取得した生出力と指標の SHA-256 も照合済みです。

| モデル | LSF | 大分類 accuracy / macro-F1 | `parse_error` | 件/秒 | ピーク VRAM |
|---|---:|---:|---:|---:|---:|
| M1 | 3479 | 1.10% / 1.59% | 142 | 0.535 | 20,593 MiB |
| M2 | 3480 | 0% / 0% | 848 | 0.773 | 80,405 MiB |
| M3 | 3481 | 0.61% / 0.88% | 0 | 0.856 | 79,853 MiB |

由来別の指標、保存先、SHA-256 を子issueに記録しました。[#3388 の全件評価記録](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7379320626)

M4 非思考モードの64件検証を登録しました。初回確認時点ではローカル資源枠を待っており、LSF 番号は未発行でした。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T130313Z_c9b425b58835_eval-3388-smoke-standard-m4"]}}