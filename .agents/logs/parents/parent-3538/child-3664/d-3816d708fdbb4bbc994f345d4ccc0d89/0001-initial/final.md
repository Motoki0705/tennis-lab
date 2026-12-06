#3664 の実装を push し、[ready PR #3676](https://github.com/Motoki0705/tennis-lab/pull/3676) を作成しました。

- Branch `codex/parent-3538-issue-3664-primary`
- HEAD `7735bc3c5d50a4e7191dc07c92af9d325fc8e50c`

推定着地・推定勝敗・DP の最尤経路・境界近傍の割当を使って、API が単一の数値を返します。まとめ・コート・ショット別・エリア別ではその数値を主表示にし、母数・推定根拠・従来の区間は「集計の詳細」に収めました。

| V6 の比較対象 | 単一値 | 区間 | 算出不可 |
|---|---:|---:|---:|
| 全2,220セル | 842 → 1,588 | 431 → 0 | 947 → 632 |
| ショット種類・打点エリアの490セル | 96 → 335 | 205 → 0 | 189 → 155 |

厳格な集計の件数と根拠は全2,220セルで一致しました。推定着地の採用は合成対照表と PostgreSQL の API 統合テストで確認しました。旧世代の Web 表示には `metrics generate` の再実行が必要です。

Python 918件、フロントエンド単体156件、Playwright のデモ97件と招待制5件、push 前の規約テスト291件を確認しました。Ruff、mypy、pre-commit、lint、型検査、デモビルドも成功しています。PR CI は進行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}