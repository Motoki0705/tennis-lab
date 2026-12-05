レビュー3件の修正を [PR #3632](https://github.com/Motoki0705/tennis-lab/pull/3632) に push しました。ブランチは `codex/parent-3538-issue-3610-primary`、HEAD は `23f0dc309e3aca58ba3e0aec0c04c1de1a3a29b0` です。

1. API と集計が S4 の打点窓全体の判定を共用し、センターラインをまたぐ場合は理由つきで保留します。旧 S4 データにはジオメトリの再抽出が必要です。
2. 保存結果が `unknown` のレットも、確かな注釈から結果と根拠イベント ID を返し、集計の母数から除きます。#3626 の `outcome` 形式にそろえました。
3. V6 の保存試行94件を打球 ID で照合しました。軌道91件と保留3件の理由内訳が一致し、サーブ指標48セルも `metrics generate` と API で一致しました。

prepush 290件、単体・契約222件、PostgreSQL・HTTP 8件、フロントエンド単体13件と型検査、pre-commit が通りました。GitHub CI は起動済みで、結果確認は親のレビュー進行に引き継ぎます。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47528890040) · [Tennis Web CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47528890018)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}