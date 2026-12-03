E005 は固定採否規則で `eligible=true` でした。validation 11クリップのうち7クリップで68フレームを回収しました。mesh 可用率は99.665%から99.852%に改善し、差は +0.187 pp（95%区間 +0.064〜+0.372 pp）。消失区間は46から29に減り、差は −17件（95%区間 −29.025〜−6件）でした。固定採点の向きと副指標はすべて差0でした。 [実験記録](https://github.com/Motoki0705/tennis-lab/blob/8e5502a7cadd98df03fb7274292b8ce099f4d858/outputs/e005/validation.nCE6wf/E005.md)

**親の追加品質条件は未達でした。** 前後の補間から90°以上ずれた回収は0件で、E002 の14件をすべて `clip_023` P4 で棄却しました。一方、弱い幾何参照と比較できた回収49件では、45°以上が18/49件、90°以上が13/49件で、前後の採用フレームはいずれも12/49件でした。`clip_024` P1 f229 は補間との差が0.46°で回収され、弱い参照との差は127.19°でした。基準に使った f228・f230 は幾何参照が欠けており、以前の「前後は参照から4°」は再現できませんでした。 [回収 CSV](https://github.com/Motoki0705/tennis-lab/blob/8e5502a7cadd98df03fb7274292b8ce099f4d858/outputs/e005/validation.nCE6wf/recovered-frames.csv) [棄却 CSV](https://github.com/Motoki0705/tennis-lab/blob/8e5502a7cadd98df03fb7274292b8ce099f4d858/outputs/e005/validation.nCE6wf/heading-rejected-frames.csv)

実行コミットは `8e5502a7cadd98df03fb7274292b8ce099f4d858`、ブランチは `codex/parent-3277-issue-3308-e005` です。CPU ジョブは668.385秒で正常終了し、既定値で再生した11クリップの NPZ は基準と SHA-256 が完全一致しました。pytest 59件と pre-commit が通過しました。実映像の目視と最終 test は未実施です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}