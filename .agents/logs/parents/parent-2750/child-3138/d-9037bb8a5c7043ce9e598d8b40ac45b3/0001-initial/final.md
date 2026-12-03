#3138 の軸 D を完了し、報告書3件と文献ノード7件を指定ブランチにコミットしました。

- ブランチ `codex/parent-2750-issue-3138-axis-d`
- コミット `4471540132c1a666423a02ba329182b8d04f0605`

**成果物**

- [スポーツ映像とテニス VLM の文献レビュー](https://github.com/Motoki0705/tennis-lab/blob/4471540132c1a666423a02ba329182b8d04f0605/knowledge/reports/tennis-vlm-sports-video-review.md)
- [資料の所在・公開条件と、硬式／ソフトテニスの規則・打法・用語の比較](https://github.com/Motoki0705/tennis-lab/blob/4471540132c1a666423a02ba329182b8d04f0605/knowledge/reports/tennis-vlm-source-survey.md)
- [コーパス設計8項目の採否案](https://github.com/Motoki0705/tennis-lab/blob/4471540132c1a666423a02ba329182b8d04f0605/knowledge/reports/tennis-vlm-corpus-proposals.md)
- 文献ノード7件。 [E2E-Spot](https://github.com/Motoki0705/tennis-lab/blob/4471540132c1a666423a02ba329182b8d04f0605/knowledge/Papers/paper-2022-e2e-spot/paper.md)、[MatchTime](https://github.com/Motoki0705/tennis-lab/blob/4471540132c1a666423a02ba329182b8d04f0605/knowledge/Papers/paper-2024-matchtime/paper.md)、[F³Set](https://github.com/Motoki0705/tennis-lab/blob/4471540132c1a666423a02ba329182b8d04f0605/knowledge/Papers/paper-2025-f3set/paper.md)、[TennisTV](https://github.com/Motoki0705/tennis-lab/blob/4471540132c1a666423a02ba329182b8d04f0605/knowledge/Papers/paper-2025-tennistv/paper.md)、[視点間の転移](https://github.com/Motoki0705/tennis-lab/blob/4471540132c1a666423a02ba329182b8d04f0605/knowledge/Papers/paper-2026-tennis-camera-transfer/paper.md)、[TennisExpert](https://github.com/Motoki0705/tennis-lab/blob/4471540132c1a666423a02ba329182b8d04f0605/knowledge/Papers/paper-2026-tennisexpert/paper.md)、[TennisVAR](https://github.com/Motoki0705/tennis-lab/blob/4471540132c1a666423a02ba329182b8d04f0605/knowledge/Papers/paper-2026-tennisvar/paper.md)

接触時刻、打法、規則上の判定を個別に監査し、同じ試合の映像・注釈・派生教材を同じ split に置く案を提出しました。調査範囲では、テニス知識のテキスト単独 CPT が映像認識を改善するかは未確認です。ISTF の公開英語規則は robots.txt が全パスの収集を拒否しており、参照用としました。資料原文と映像の収集・保存は行っていません。 [TennisVAR の実験条件](https://arxiv.org/html/2608.12920v1#S5) · [ISTF robots.txt](https://softtennis-istf.com/robots.txt)

指定ブランチと `origin/main` への仮統合の両方で knowledge 検証はエラー・警告0件でした。関連テスト5件とローカルリンク44件の確認も通過しました。コミット時の ruff・mypy は文書のみのため対象外でした。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}