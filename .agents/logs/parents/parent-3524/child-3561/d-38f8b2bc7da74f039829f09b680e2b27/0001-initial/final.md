互換表16件、実行キーの正規化、旧選手ID連結マーカーの照合を削除しました。ブランチ `codex/parent-3524-issue-3561-primary` のコミットは `0e58cba5284a235351d9f09cb6ebbbcdce6b26f6` です。 [#3561](https://github.com/Motoki0705/tennis-lab/issues/3561)

現行キーでの保存・`load`・公開スキップを含む回帰テスト60件と、pre-commit の Ruff・mypy が通りました。旧マーカー照合を一時的に戻すと、拒否テストが意図どおり失敗しました。`main_fp32_cache.tar.gz` は旧追跡・選別スキーマの拒否テストで使うため保持しました。

PostgreSQL 17 を使う analytics・関連テストと prepush を起動しました。両方の成功確認後に push し、`Closes #3561` を付けた ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T080255Z_f72a3b21c866_i3561-acceptance","20261205T080255Z_0e87a7f60b85_prepush"]}}