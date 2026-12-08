38,035セルのAO bake・結合と、材質分解10,000更新が完了しました。初回本番までのS1累計は **2.141 GPU時間**です。 [段階別の実行証拠](https://github.com/Motoki0705/tennis-lab/blob/c3a9a4e2ce49f6973ab82da7a8369b64fe4c81f8/knowledge/runs/run-court-weather-sun-gsir/appearance-first-attempt-evidence.json)

QAは、作成した材質checkpoint参照に `stage` が欠けていたため、描画前に停止しました。生成4件は合格receiptがないため停止し、編集JPEGは0件です。参照を修正し、CPUテスト19件が通過しました。完成済みAOと材質を再利用し、同じ2 texel補正でQAと生成4件だけを再投入しました。

[#3193](https://github.com/Motoki0705/tennis-lab/pull/3193) の本文を更新しました。再投入時のHEADは `c80be52ba49a49f217dc69d7383139eb71a3470a`、初回の証拠を追記したローカルHEADは `c3a9a4e2ce49f6973ab82da7a8369b64fe4c81f8` です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203595400821479839_2026-12-04T17-16-39-178520160Z_2719927_i2710-gsir-appearance-render-0768-r1.job"]}}