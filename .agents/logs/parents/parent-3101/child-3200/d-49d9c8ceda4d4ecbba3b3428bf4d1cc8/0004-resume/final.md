[PR #3212](https://github.com/Motoki0705/tennis-lab/pull/3212) の正式レビューの指摘5件を、同じブランチの `2f05e66d94e22ceea6bfd89f274db6034eabd7cd` に修正しました。

5件とも回帰テストで修正前の失敗を再現し、修正後の対象テストと pre-commit の Ruff・mypy が通過しました。旧世代が一時v7 DBと旧形式のClaude経路を使えること、同じDBをv8へ移行すると旧世代が拒否することも再確認しました。

回帰スイートとpush前の規約テストを起動しました。両方の結果を確認してから、同じPRへpushし、本文の検証証拠を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T220702Z_c6a922bce66a_board-3212-major-regression","20261201T220703Z_a925599df7b0_board-3212-major-prepush"]}}