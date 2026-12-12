#4452 の実装・GPU 評価・Drive 保存・knowledge 登録が完了しました。検証済みの最終 HEAD は `a9041bbe6ff8885a6345ea8070438cab863221ff` です。 [PR #4465](https://github.com/Motoki0705/tennis-lab/pull/4465)

混合 SFT epoch-03 を、コンテキスト11,920 tok・出力上限5,120 tokで評価しました。全件 val と固定 pilot の全1,379問で出力枠を確認し、LSF **4307〜4311** の5件が完了しました。 [評価条件・指標表・出力長分布](https://github.com/Motoki0705/tennis-lab/blob/a9041bbe6ff8885a6345ea8070438cab863221ff/knowledge/nodes/event_vlm/000065-group-i4452-m2-ep03-rl-pre-5120.md)

| 全件 val | Greedy | n=8 pass@1 | maj@8 | pass@8 |
| --- | ---: | ---: | ---: | ---: |
| A1 kind | 60.17% | 61.17% | 74.75% | 92.16% |
| A1 subtype | 49.02% | 48.67% | 61.03% | 84.19% |
| A1 完全一致 | 47.17% | 46.88% | 58.84% | 81.37% |
| DB QA | 29.12% | 28.73% | 44.39% | 69.69% |

固定 pilot は全7,168件で生成・token entropy・採点を完了しました。1024→5120 tokで、打ち切り率は **56.57%→23.41%**、pass@1 は **25.96%→38.67%**、pass@64 は **79.46%→91.96%**、階層報酬の zero-variance は **25.00%→13.73%**でした。 [pilot の Drive 成果物](https://drive.google.com/drive/folders/1Dk2gVmBBSw5mfUrwHurjKLsBpbizvlL7)

関連テスト195件、push 前規約テスト276件、`kg_validate.py --check-summary` が通過しました。RL 後の再実行手順は README にあります。#4451 との設定値の直接照合テストは、親の指示どおり後からマージする側で確認します。 [再実行手順](https://github.com/Motoki0705/tennis-lab/blob/a9041bbe6ff8885a6345ea8070438cab863221ff/src/tasks/event_vlm/evaluation/README.md#rl-val-comparison-at-5120-tokens)

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4465,"head":"a9041bbe6ff8885a6345ea8070438cab863221ff","verification":[{"status":"passed","summary":"最終HEADで関連テスト195件、push前規約テスト276件に合格。kg_validate --check-summaryは976ノードを検査しエラー・警告0件"},{"status":"passed","summary":"LSF 4307〜4311で全件valと固定pilotが完了。全1,379問の出力枠、Drive保存、元ファイルのSHA-256を照合"},{"status":"passed","summary":"pilot全7,168件でv2の生成・token entropy・採点を確認。1024 tok条件との比較、5 runと1 group、RL後の再実行手順をPRへ反映"}]}