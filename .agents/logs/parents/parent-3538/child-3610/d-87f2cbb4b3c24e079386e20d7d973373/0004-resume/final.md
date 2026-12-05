[PR #3632](https://github.com/Motoki0705/tennis-lab/pull/3632) のレビュー3件に対応し、`23f0dc309e3aca58ba3e0aec0c04c1de1a3a29b0` にコミットしました。

1. API と集計が S4 の打点窓全体の判定を共用し、センターラインをまたぐサーブを理由つきで保留します。
2. 保存結果が `unknown` のレットも、確かな注釈から結果と根拠イベント ID を返し、集計の母数から除きます。#3626 を取り込み、結果を共通の `outcome` 形式にそろえました。
3. V6 照合で保存試行と打球 ID を比較し、94試行・91軌道・保留3件の理由内訳を必須にしました。サーブ行や軌道が全欠落するケースを回帰テストで拒否しました。

単体・契約222件、PostgreSQL・HTTP 8件、フロントエンド単体13件と型検査、pre-commit が通りました。V6 再照合と prepush の成功を受けて、同じ PR に push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T140224Z_7386beb602aa_v6-3610-round1","20261205T140224Z_b2ded688aa99_prepush-3610-round1"]}}