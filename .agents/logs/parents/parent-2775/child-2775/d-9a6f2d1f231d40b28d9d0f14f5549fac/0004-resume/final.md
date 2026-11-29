正式レビューの6件を修正前のテストで再現し、`91c7b40a94760b3900b1918b895ee41b8991cf97` で修正しました。設定変更と無効化で上流 CLIP キャッシュを再利用すること、クリップ切替途中の中断から旧版へ復旧できることを確認しました。公開手順と復旧条件は pipeline README に記載しました。

- 実装のローカル HEAD `159433791626ce2c979b8775a3312d609391e854`。ruff・mypy・pre-commit が通過し、main に対する25ファイルのキャッシュ互換性を照合済みです。[PR #2879](https://github.com/Motoki0705/tennis-lab/pull/2879)
- 記録のローカル HEAD `92079ee4820fdbcf428614b5e0fa7e176b34bf01`。固定キャッシュ69クリップで3プリセットの指標と出力 SHA-256 を再現しました。窓クラスタリングは dev Pair F1 0.932191、test 0.854701、両分割で FMR 0 でした。既定の記述子集約と連結は CPU 50.950 ms でした。[PR #2880](https://github.com/Motoki0705/tennis-lab/pull/2880)

統合後の関連 pytest、固定 HEAD での再現、ナレッジ検証を起動しました。pytest には Alembic などのロック済み依存を作業専用ディレクトリから供給しています。結果を受け取ったターンで確認し、同じ2件の PR に push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T075136Z_3111508c8b9d_i2775-round1-pytest","20261129T075244Z_af2cc0132710_i2775-round1-cache-proof","20261129T075244Z_cb07cd97cb07_i2775-round1-knowledge-check"]}}