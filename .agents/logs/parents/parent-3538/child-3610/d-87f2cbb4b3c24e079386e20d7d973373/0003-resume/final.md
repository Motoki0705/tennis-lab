#3610 の実装を push し、ready PR を作成しました。3D軌道の実装を共用するため、ベースは #3590 の PR ブランチです。[PR #3632](https://github.com/Motoki0705/tennis-lab/pull/3632) · [ベース PR #3626](https://github.com/Motoki0705/tennis-lab/pull/3626)

- ブランチ `codex/parent-3538-issue-3610-primary`、HEAD `6fd965640d39881751d8f4ba256f3174412f0f16`
- V6 の69ポイント・94サーブを照合しました。サーブ指標48セルを含む全2,184セルが `metrics generate` と API で一致しました。3D軌道は91件を取得し、残る3件は打点座標または連続サンプルの不足で保留しました。
- 規約テスト290件、Python単体・契約157件、PostgreSQL・HTTP 5件、フロントエンド単体13件と型検査、pre-commit が通りました。

GitHub CI の起動を確認しました。結果確認は親のレビュー進行に引き継ぎます。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47525854194) · [Tennis Web CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47525854212)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}