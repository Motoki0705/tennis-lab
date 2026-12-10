# 明治 V6 の前後比較

train と val は開発データ。test は件数を集計した。系列の local は保存した支持候補のローカル判定、系列確定はその試合系列の勝者の合意。確認した誤りの分母は独立な参照と照合できた件数。

| 構成 | split | 確定 | 保留 | 事実の誤り/照合 | local 勝者 | local 誤り | 系列勝者 | strict | teacher | practical | QA | QA の誤り/照合 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| annotated_sequence | train | 4,677 → 4,751 | 1,073 → 748 | 2/768 → 3/737 | 26 → 36 | 0 → 0 | 34 → 41 | 4,677 → 4,751 | 4,677 → 4,777 | 5,128 → 5,031 | 1,494 → 1,494 | 0/183 → 1/201 |
| annotated_sequence | val | 1,223 → 1,248 | 251 → 175 | 0/245 → 0/246 | 3 → 7 | 0 → 0 | 5 → 9 | 1,223 → 1,248 | 1,223 → 1,253 | 1,339 → 1,318 | 401 → 400 | 0/66 → 0/75 |
| annotated_sequence | test | 1,096 → 1,118 | 264 → 201 | — | 7 → 8 | — | 8 → 9 | 1,096 → 1,118 | 1,096 → 1,123 | 1,209 → 1,189 | 0 → 0 | — |
| auto | train | 1,845 → 2,575 | 1,578 → 2,008 | 5/787 → 5/709 | 24 → 25 | 0 → 0 | 28 → 28 | 1,845 → 2,575 | 2,368 → 3,090 | 2,371 → 3,178 | 812 → 807 | 2/155 → 2/158 |
| auto | val | 494 → 686 | 413 → 558 | 1/246 → 1/223 | 6 → 6 | 0 → 0 | 8 → 8 | 494 → 686 | 647 → 831 | 647 → 851 | 231 → 224 | 1/42 → 1/41 |
| auto | test | 422 → 578 | 345 → 449 | — | 4 → 5 | — | 6 → 7 | 422 → 578 | 535 → 687 | 537 → 708 | 0 → 0 | — |
| reviewed_sequence | train | 2,780 → 4,850 | 790 → 823 | 2/768 → 3/737 | 26 → 36 | 0 → 0 | 34 → 41 | 2,780 → 4,850 | 2,780 → 4,876 | 2,802 → 5,205 | 1,492 → 1,494 | 0/183 → 1/201 |
| reviewed_sequence | val | 699 → 1,270 | 187 → 199 | 0/245 → 0/246 | 3 → 7 | 0 → 0 | 5 → 9 | 699 → 1,270 | 699 → 1,275 | 713 → 1,364 | 400 → 400 | 0/66 → 0/75 |
| reviewed_sequence | test | 657 → 1,140 | 195 → 224 | — | 7 → 8 | — | 8 → 9 | 657 → 1,140 | 657 → 1,145 | 662 → 1,234 | 0 → 0 | — |

## クリップ内の勝者確定と着弾判定の比較

| 構成 | split | 改善前 | main の点判定 | 当てはめ接続あり |
| --- | --- | --- | --- | --- |
| annotated_sequence | train | 26 | 36 | 33 |
| annotated_sequence | val | 3 | 7 | 6 |
| annotated_sequence | test | 7 | 8 | 8 |
| auto | train | 24 | 25 | 26 |
| auto | val | 6 | 6 | 4 |
| auto | test | 4 | 5 | 5 |
| reviewed_sequence | train | 26 | 36 | 33 |
| reviewed_sequence | val | 3 | 7 | 6 |
| reviewed_sequence | test | 7 | 8 | 8 |

当てはめを接続した構成で保留に移った点。

| 構成 | split | クリップ | 接続時の保留理由 |
| --- | --- | --- | --- |
| annotated_sequence | train | clip_010 | near_line |
| annotated_sequence | val | clip_032 | trajectory_residual_too_large |
| annotated_sequence | train | clip_044 | second_bounce_side_unresolved |
| annotated_sequence | train | clip_055 | trajectory_ground_contact_unresolved |
| auto | val | clip_029 | second_bounce_side_unresolved |
| auto | val | clip_032 | contact_side_unknown |
| reviewed_sequence | train | clip_010 | near_line |
| reviewed_sequence | val | clip_032 | trajectory_residual_too_large |
| reviewed_sequence | train | clip_044 | second_bounce_side_unresolved |
| reviewed_sequence | train | clip_055 | trajectory_ground_contact_unresolved |

## train から導出した方針

| 構成 | 追加群 | 消失群 | relax | estimate | reject | 判定なし |
| --- | --- | --- | --- | --- | --- | --- |
| annotated_sequence | 24 | 13 | 0 → 2 | 4 → 7 | 0 → 0 | 64 → 70 |
| auto | 34 | 8 | 1 → 3 | 2 → 6 | 3 → 0 | 35 → 58 |
| reviewed_sequence | 34 | 12 | 0 → 2 | 4 → 7 | 4 → 0 | 49 → 70 |

## 試合単位の統計

統計セルは試合単位で保存される。split ごとのセルは出力契約に存在しない。

| 構成 | 読み出し | 値あり | 区間 | 算出不可 | 値・区間の変化 | 追加 | 消失 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| annotated_sequence | practical | 1,859 → 1,848 | 296 → 296 | 1,149 → 1,160 | 1220 | 0 | 0 |
| annotated_sequence | strict | 529 → 559 | 676 → 747 | 2,099 → 1,998 | 576 | 0 | 0 |
| auto | practical | 984 → 978 | 304 → 296 | 2,056 → 2,030 | 566 | 40 | 80 |
| auto | strict | 84 → 84 | 78 → 81 | 3,182 → 3,139 | 17 | 40 | 80 |
| reviewed_sequence | practical | 2,099 → 2,079 | 294 → 294 | 1,019 → 1,039 | 1188 | 0 | 0 |
| reviewed_sequence | strict | 1,208 → 1,260 | 741 → 811 | 1,463 → 1,341 | 1079 | 0 | 0 |

## #3802 の着弾ライン参照

| split | 参照数 | 旧版の確定 | #3802 の確定 | 今回の確定 | 今回の誤り |
| --- | --- | --- | --- | --- | --- |
| train | 137 | 130 | 129 | 129 | 0 |
| val | 36 | 32 | 32 | 32 | 0 |
| train + val | 173 | 162 | 161 | 161 | 0 |
