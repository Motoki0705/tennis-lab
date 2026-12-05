# 親の判断：E012 の最終 test の証拠の置き場所

- **原本9ファイルは、`knowledge/reports/match-sequence-confirmation-final-test/` にそのまま残してください。**
  - `knowledge/docs/artifacts-and-maintenance.md` の保存基準は、冒頭で「この節の容量・種別の制約は `runs/` に適用する。文書ライブラリ、reports、Web UI には一律に適用しない」としています。`reports/` には、大きな比較の bundle の前例もあります（`review-model-comparison-20261111`）。
  - 9ファイルは `SHA256SUMS` でひとそろいとして検証できる形なので、分けたり写したりしないでください（二重管理になります）。
  - 前の指示の「`knowledge/reports/` 側には残さない」は取り消します。
- **E012 の run ノード**には、証拠ファイルを写さないでください。本文から `reports/` の原本へ相対リンクしてください。
  - 本文に、主要な9ファイルの SHA-256 と、判定の要点（`judgment.json`・`compare.json` の結論）を書いてください。
  - train・val の根拠は、研究記録（`experiments/E012.md`・`E014.md`）へリンクしてください。
  - run ノードに必須のファイル（`run.json` など）が `kg_validate` で求められる場合は、上限内の小さなものだけを置いてください。
- そのうえで、保留していた残り（E012 の run、group ノード、`summary.md`、push、PR #3521 の本文）を、前の指示どおりに進めてください。PR は draft のままにしてください。
