[PR #2825](https://github.com/Motoki0705/tennis-lab/pull/2825) をreadyで作成しました。CIは起動済みです。  
ブランチ `codex/parent-2742-issue-2742-solver`、HEAD `6b8db3ea6a5c2c6d1072ccfba39f4303e6e82d2a`

B0/B1/B2/R1/R2は `orientation_mode` と `orientation_weight`、S0–S3は `solver_method` と `max_nfev` で切り替えます。既定はB0/S0です。成功・失敗の数値診断、窓と再試行の費用、配置後の各判定の有効数を `body_placement` に保存します。

**clip_016の選手ID 3、f0–1005の予備計測**

| 条件 | 全区間solve | 最終／総nfev | 区間wall秒 | root／heading／mesh有効 |
|---|---|---:|---:|---:|
| S0 | 上限で停止 | 200／200 | 23.77 | 0／0／0 |
| S1 | 収束 | 203／203 | 31.55 | 1,006／1,006／986 |
| S2 | 収束 | 4／372 | 14.84 | 1,006／1,006／986 |
| S3 | 上限で停止後、再試行で収束 | 4／572 | 76.92 | 1,006／1,006／986 |

S0は保存済みの有効マスクと棄却理由を再現しました。S1が203回目に `ftol` を満たしたため、この区間の直接の停止要因は200回の上限でした。初期costの165.43のうち159.72が補正yawの時間項で、補正角の隣接差は最大171.74°でした。各フレームの支持は6–17点、初期Jacobianの条件数は約313でした。初期値・重み・区間長それぞれの寄与は未確定です。S2では、収束しなかった1窓の有限なcost改善も初期化に使い、最終の全区間solveで収束を確認しました。 [計測JSON](https://github.com/Motoki0705/tennis-lab/blob/6b8db3ea6a5c2c6d1072ccfba39f4303e6e82d2a/outputs/body-placement-study/clip016-solver-pilot.json) · [再現スクリプト](https://github.com/Motoki0705/tennis-lab/blob/6b8db3ea6a5c2c6d1072ccfba39f4303e6e82d2a/outputs/body-placement-study/clip016_solver_pilot.py)

配置・設定の99件、旧export・設定読込の28件、最終HEADで再実行したtraceの12件、ruff・mypyが通過しました。合成試験では純yawでの既存項との一致、SO(3)の数値微分、wrap・四元数符号、短窓と全区間のcost差・勾配の一致を確認しました。単発のsource反転を入れた系列で、R1は真の旋回速度7.8 rad/sと手首速度を再現しました。

残る検証は、同一予算での複数clip比較、実データでのB/R比較、回復区間の4視点での品質確認、F1/F2/O1です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}