#3808 の再計測を完了しました。得点判定を main の観測位置と飛行範囲の規則に戻し、新規コンテナ `tennis-lab-3714-3808-main-rules-v6` で明治 V6 の3構成を取り込みから QA まで再生成しました。全段で953.04秒でした。

| 構成 | クリップ内の勝者確定 | 試合系列の勝者確定 | 確定事実の参照不一致 | QA 設問数 |
| --- | ---: | ---: | ---: | ---: |
| `reviewed_sequence` | 29 → 43 | 39 → 50 | 2 → 3 | 1,892 → 1,894 |
| `annotated_sequence` | 29 → 43 | 39 → 50 | 2 → 3 | 1,895 → 1,894 |
| `auto` | 30 → 31 | 36 → 36 | 6 → 6 | 1,043 → 1,031 |

表は train・val の改善前から今回への変化です。クリップ内で確定した勝者の誤りは3構成とも0件で、親の参照結果との点別差分も0件でした。#3802 の固定ライン参照173件では、確定162 → 161件、誤り0件でした。test は各構成11クリップの件数を集計しました。

注釈付き2構成で増えた不一致は同じ `clip_026` のサーブです。S4 は `out_long`、返球に基づく参照は `in`、GT v2 は `unknown` でした。不一致一覧に残し、教師への採用判断に向けて試行と接地の映像照合を提案しました。

- 前後比較と、改善前・今回・接続ありの3状態の点別表を出力しました。 [比較 JSON](https://github.com/Motoki0705/tennis-lab/blob/248b8de0c2ee88146e278577cd62e27fc0b24c86/outputs/issue-3808/restore-main/comparison/before_after.json) · [集計表](https://github.com/Motoki0705/tennis-lab/blob/248b8de0c2ee88146e278577cd62e27fc0b24c86/outputs/issue-3808/restore-main/comparison/report.md) · [点別表](https://github.com/Motoki0705/tennis-lab/blob/248b8de0c2ee88146e278577cd62e27fc0b24c86/outputs/issue-3808/restore-main/comparison/point-comparison.csv)
- 保留の由来つき scenes を書き出しました。 [レビュー済み](https://github.com/Motoki0705/tennis-lab/blob/248b8de0c2ee88146e278577cd62e27fc0b24c86/outputs/issue-3808/restore-main/remeasured/reviewed_sequence/scenes.json) · [注釈のみ](https://github.com/Motoki0705/tennis-lab/blob/248b8de0c2ee88146e278577cd62e27fc0b24c86/outputs/issue-3808/restore-main/remeasured/annotated_sequence/scenes.json) · [Auto](https://github.com/Motoki0705/tennis-lab/blob/248b8de0c2ee88146e278577cd62e27fc0b24c86/outputs/issue-3808/restore-main/remeasured/auto/scenes.json)

回帰1,002件、push 前の規約テスト296件、Ruff、mypy に合格しました。試行番号未確定の Auto フォールトも正常に処理しました。記録 PR の HEAD で比較を再実行し、7出力の SHA-256 が一致しました。

- 実装 HEAD `248b8de0c2ee88146e278577cd62e27fc0b24c86`。 [PR #3833](https://github.com/Motoki0705/tennis-lab/pull/3833)
- 記録 HEAD `5590dd3764f3b710f5eec2211497ed3fbcd1d9a8`。 [PR #3834](https://github.com/Motoki0705/tennis-lab/pull/3834)

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3833,"head":"248b8de0c2ee88146e278577cd62e27fc0b24c86","verification":[{"status":"passed","summary":"回帰1,002件、規約テスト296件、Ruff、mypyに合格"},{"status":"passed","summary":"V6の3構成をQAまで再生成。train・valの勝者確定は43・43・31点、誤り0件、親の参照との点別差分0件"},{"status":"passed","summary":"記録PR #3834のHEADで再実行し、比較7出力のSHA-256が一致"},{"status":"not_run","summary":"testの正誤は親の一度限りの採点に残した"}]}