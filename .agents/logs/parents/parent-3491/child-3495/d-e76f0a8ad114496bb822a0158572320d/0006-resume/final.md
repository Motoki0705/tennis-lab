E007 の無介入では、得点後スコアの正しい確定が終端なしで28→30点、終端ありで30→32点に増えました。増えたのは両モードとも `clip_041` と `clip_042` で、E001 の上限との差は0点です。誤確定は0件で、`clip_041` の `e011` は保留のため、サーブ結果の誤確定には数えられませんでした。 [無介入の点別照合と上限](https://github.com/Motoki0705/tennis-lab/blob/505aa37b1756ae91e33feed1134fa1bbcfc417ea/outputs/e007/control-train.json)

両モードとも E4 ±1 の seed 42・44 と E4 ±2 の全3 seed で、1クリップ1得点を満たす経路がありませんでした。全条件を要する `compare` の前提が成立しなかったため、この10条件の不成立を記録し、経路がある残りの条件を固定の採点関数で集計するジョブを投入しました。計測 commit は `505aa37b1756ae91e33feed1134fa1bbcfc417ea` です。 [不成立条件の記録](https://github.com/Motoki0705/tennis-lab/blob/505aa37b1756ae91e33feed1134fa1bbcfc417ea/outputs/e007/failed-evaluation.json)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T011053Z_4d4c3d75adc5_e007-feasible-scores"]}}