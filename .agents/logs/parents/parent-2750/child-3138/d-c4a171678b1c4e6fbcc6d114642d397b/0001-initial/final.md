#3138の軸Cを調査し、文献レビューと設計提案をコミットしました。

ブランチ `codex/parent-2750-issue-3138-axis-c`  
コミット `baf974589cb305dd5c5a8ea405da277752de3c0d`

- [文献レビュー](https://github.com/Motoki0705/tennis-lab/blob/baf974589cb305dd5c5a8ea405da277752de3c0d/knowledge/reports/tennis-vlm-corpus-axis-c.md) — 指定6件と追加5件の方法、結果、適用限界を記録。
- [設計提案](https://github.com/Motoki0705/tennis-lab/blob/baf974589cb305dd5c5a8ea405da277752de3c0d/knowledge/reports/tennis-vlm-corpus-axis-c-proposals.md) — 知識体系、出典管理、品質rubric、知識密度、混合比、split、終了基準、CPT形式の採否案。
- 書誌ノード6件 — [Cosmopedia](https://github.com/Motoki0705/tennis-lab/blob/baf974589cb305dd5c5a8ea405da277752de3c0d/knowledge/Papers/paper-2024-cosmopedia/paper.md)、[FinePhrase](https://github.com/Motoki0705/tennis-lab/blob/baf974589cb305dd5c5a8ea405da277752de3c0d/knowledge/Papers/paper-2026-finephrase/paper.md)、[Beyond Rephrasing](https://github.com/Motoki0705/tennis-lab/blob/baf974589cb305dd5c5a8ea405da277752de3c0d/knowledge/Papers/paper-2026-beyond-rephrasing/paper.md)、[Rho-1](https://github.com/Motoki0705/tennis-lab/blob/baf974589cb305dd5c5a8ea405da277752de3c0d/knowledge/Papers/paper-2024-rho-1/paper.md)、[DoReMi](https://github.com/Motoki0705/tennis-lab/blob/baf974589cb305dd5c5a8ea405da277752de3c0d/knowledge/Papers/paper-2023-doremi/paper.md)、[Demystifying Synthetic Data](https://github.com/Motoki0705/tennis-lab/blob/baf974589cb305dd5c5a8ea405da277752de3c0d/knowledge/Papers/paper-2025-demystifying-synthetic-data/paper.md)。既存の `tennis_scene` トピックに登録しました。

出典と成立条件を追える章節を作り、自然文のみと合成教材を一部混ぜた版を同一token予算で比べる案です。合成20%は比較用の仮値です。最終混合比と指定VLMの映像認識・能力保持への効果は未確認です。

pytestは214件通過。`knowledge` 検証はブランチ基点と最新mainへの仮適用の両方でエラー・警告0件でした。pre-commitは実行済みで、ruff・mypyの対象は0件です。PRとmergeは統合担当へ引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}