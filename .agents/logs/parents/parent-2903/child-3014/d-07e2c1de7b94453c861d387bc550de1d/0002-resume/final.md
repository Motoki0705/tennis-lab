正式レビューの major 1件を修正し、同じ ready PR に push しました。 [PR #3016](https://github.com/Motoki0705/tennis-lab/pull/3016)

- ブランチ `codex/parent-2903-issue-3014-primary`
- 完全な HEAD `86b876e3cbcc40b032f51131eeca5d3d3c18dfcb`

拒否時は `markdown-it-py` で最上位の `json` フェンスを特定します。字下げした JSON ブロックに補足があれば別節への移動を案内し、4連フェンス内の例だけなら必要な JSON ブロックの書式を案内します。 [CommonMark のフェンス仕様](https://spec.commonmark.org/0.31.2/#fenced-code-blocks)

`test_pr_execution_evidence_diagnoses_section_format` に指摘の2例と波線フェンスの2例を追加しました。単体・文書155件、CLI 回帰12件、pre-commit が通過しました。31,169例で実装前の main、レビュー時の HEAD、修正後の HEAD を比較し、受理・拒否と受理時の値が一致しました。

現 HEAD の CI 起動を確認しました。`merge-continue` は担当親に引き継ぎます。 [PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46451055340)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}