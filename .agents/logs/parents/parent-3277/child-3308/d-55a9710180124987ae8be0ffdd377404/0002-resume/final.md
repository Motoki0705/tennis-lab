E006 を完了し、[実験記録](https://github.com/Motoki0705/tennis-lab/blob/3f25203c20cdf0fc4bc8aa1c364bc3ae2ecc70c8/knowledge/research/meiji-player-gap-heading/experiments/E006.md)を `codex/parent-3277-issue-3308-e006` の `3f25203c20cdf0fc4bc8aa1c364bc3ae2ecc70c8` にコミットしました。

- 基準の clip 平均 heading P95 は、身体区間ごとの円周平均を引くと **17.004° → 15.962°**。135°以上の22行のうち、胴体軸の差が10°以内だったのは4行、20°超は15行でした。
- **6条件とも採用条件を満たしませんでした。** S6 は P95 が −0.346°［−0.604, −0.084］、mesh 可用率が +0.085 pp 改善しました。135°以上は22 → 24行で、消失区間と新規固定点欠測も非劣性条件を外れました。
- S6 は38行を回収し、7行を新たに棄却しました。弱い参照がある回収30行のうち7行が90°以上ずれていました。[回収フレーム明細](https://github.com/Motoki0705/tennis-lab/blob/3f25203c20cdf0fc4bc8aa1c364bc3ae2ecc70c8/outputs/e006/audit.mhv2oB/analysis/recovered-frames.csv)

初回ジョブの出力先の競合を修正し、固定評価コミットで validation 11 clip の全条件を採点しました。pytest 24件と成果物の SHA-256 照合が通過しました。ナレッジ検証は最新 `main` に記録だけを適用して再確認し、エラー・警告ともに0でした。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}