ブランチ `codex/parent-3491-issue-3494-primary` の HEAD `79c6c604a85a3be2c14df5baee201c7e8e6c7c3f` を push し、実行証拠を追記して ready にしました。[PR #3502](https://github.com/Motoki0705/tennis-lab/pull/3502)

- 生成資料4ファイルの SHA-256 を照合し、全69点を検証して参照 v2 を同じハッシュで再生成しました。clip_006 は見直し待ちで、M3 の参照は68点です。[参照 v2 の再現手順](https://github.com/Motoki0705/tennis-lab/blob/79c6c604a85a3be2c14df5baee201c7e8e6c7c3f/knowledge/runs/run-i3494-terminal-cause-gt-v2/README.md)
- 両モードの train・val baseline は、RSS と計時を除いた採点出力が2回で一致しました。終端条件ありでは train の M1 が28/47から30/47になりました。E4 では誤確定と経路の欠落が残り、test の採点は未実施です。[baseline の記録](https://github.com/Motoki0705/tennis-lab/blob/79c6c604a85a3be2c14df5baee201c7e8e6c7c3f/knowledge/research/match-sequence-confirmation/baseline.md)
- 関連 pytest 95件、PostgreSQL 17 の25件、移設後の関連テスト5件、push 前の規約テスト297件が成功しました。実装コミットの Ruff・mypy は成功し、移設コミットは対象ファイルなしでした。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47451365430) と [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/47451365368) は実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}