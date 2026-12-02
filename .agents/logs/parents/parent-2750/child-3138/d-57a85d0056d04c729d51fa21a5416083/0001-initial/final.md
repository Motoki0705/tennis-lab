#3138の軸Bを担当ブランチにコミットしました。起点4本と追加5本を調査し、言語別のフィルタ校正、希少な知識の保持、出典グループ単位のsplit、代理指標での終了条件を提案しました。

- ブランチ `codex/parent-2750-issue-3138-axis-b`
- コミット `ca297ebd473082cf98f3cdadddfcf3d30017ea0c`

**成果ファイル**

- [先行研究レビュー](https://github.com/Motoki0705/tennis-lab/blob/ca297ebd473082cf98f3cdadddfcf3d30017ea0c/knowledge/reports/tennis-cpt-web-corpus-review.md)
- [設計8項目の採否案](https://github.com/Motoki0705/tennis-lab/blob/ca297ebd473082cf98f3cdadddfcf3d30017ea0c/knowledge/reports/tennis-cpt-web-corpus-proposals.md)
- 文献ノード9件を既存トピック `tennis_scene` に登録しました。
  - [FineWeb / FineWeb-Edu](https://github.com/Motoki0705/tennis-lab/blob/ca297ebd473082cf98f3cdadddfcf3d30017ea0c/knowledge/Papers/paper-2024-fineweb/paper.md)、[DataComp-LM](https://github.com/Motoki0705/tennis-lab/blob/ca297ebd473082cf98f3cdadddfcf3d30017ea0c/knowledge/Papers/paper-2024-datacomp-lm/paper.md)、[D4](https://github.com/Motoki0705/tennis-lab/blob/ca297ebd473082cf98f3cdadddfcf3d30017ea0c/knowledge/Papers/paper-2023-d4/paper.md)、[CuraWeb](https://github.com/Motoki0705/tennis-lab/blob/ca297ebd473082cf98f3cdadddfcf3d30017ea0c/knowledge/Papers/paper-2026-curaweb/paper.md)
  - [Leeほかの重複除去研究](https://github.com/Motoki0705/tennis-lab/blob/ca297ebd473082cf98f3cdadddfcf3d30017ea0c/knowledge/Papers/paper-2022-deduplicating-training-data/paper.md)、[FineWeb2](https://github.com/Motoki0705/tennis-lab/blob/ca297ebd473082cf98f3cdadddfcf3d30017ea0c/knowledge/Papers/paper-2025-fineweb2/paper.md)、[Web Crawling Opt-Outs](https://github.com/Motoki0705/tennis-lab/blob/ca297ebd473082cf98f3cdadddfcf3d30017ea0c/knowledge/Papers/paper-2025-web-crawling-opt-outs/paper.md)、[Leverage Score Sampling](https://github.com/Motoki0705/tennis-lab/blob/ca297ebd473082cf98f3cdadddfcf3d30017ea0c/knowledge/Papers/paper-2026-leverage-score-sampling/paper.md)、[DataComp-VLM](https://github.com/Motoki0705/tennis-lab/blob/ca297ebd473082cf98f3cdadddfcf3d30017ea0c/knowledge/Papers/paper-2026-datacomp-vlm/paper.md)

コミット後の `kg_validate` はエラー・警告ともに0件。文献登録テスト1件が通過し、公開参照先54件と文献ノードの相互リンクを確認しました。pre-commitのruff・mypyとprepushは差分に該当する検査がありませんでした。

CuraWebの査読状況と公式再現実装は未確認です。選別閾値と自然文・合成教材の最終比率は保留案とし、既存Video VLMへのテキストCPTの効果は次段階の検証事項に残しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}