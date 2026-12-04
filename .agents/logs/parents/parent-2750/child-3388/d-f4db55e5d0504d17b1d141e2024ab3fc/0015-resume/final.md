LSF 3478 で、M1〜M3 は各20件すべて停止トークンで終了しました。全60件の生出力を確認し、無意味な反復や特殊トークンの残留は見当たりませんでした。3モデルとも再採点が保存済み指標と一致しました。

| モデル | 推論経路 | 件/秒 | ピーク VRAM |
|---|---|---:|---:|
| M1 | Transformers、batch 4 | 0.446 | 18,427 MiB |
| M2 | vLLM `LLM.chat`、batch 8 | 0.816 | 80,319 MiB |
| M3 | vLLM `LLM.chat`、batch 8 | 0.874 | 79,231 MiB |

M2 の20件はコードフェンス付き配列だったため、厳格採点ではすべて `parse_error` でした。生出力の SHA-256 と検証結果を子issueに記録しました。[#3388 の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7377166532)

HEAD `e4c5456bc2825d557257f10fb37767678a837ea4` で、M1〜M3 の val 全848件を順に投入する処理を起動しました。M1 は `submit.sh` の実行中です。全件評価と Drive 保存を確認後、M4 の非思考モードへ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T114617Z_fc182a32abbb_eval-3388-production-standard-m123"]}}