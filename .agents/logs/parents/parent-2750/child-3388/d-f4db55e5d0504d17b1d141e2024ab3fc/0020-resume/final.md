M4 非思考モードは、1024トークンで**本番前の関門を通過**しました。LSF 3483 では前回と同じ64件すべてが停止トークンで終了し、無意味な反復や特殊トークンの残留はありませんでした。前回途中で切れた13件も完結しました。コードフェンスや説明文が付いたため、厳格採点では64件とも `parse_error` です。

生成長は中央値31、p95 295、最大545トークンでした。ピーク VRAM は80,481 MiB（先取り込み）、モデル読み込みは51.01 GiB、KV キャッシュ確保は26.77 GiBでした。[#3388 の再検証記録](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7381604316)

HEAD `59ed52700eb2df1494759a522c6aa11ba04462ec` で val 全848件の本番投入を開始しました。Drive 保存と再採点を確認後、思考モードの64件検証に進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T143108Z_ec7f76f8972d_eval-3388-production-m4-nonthinking"]}}