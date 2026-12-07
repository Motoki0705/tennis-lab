#3737 の実装と明治 V6 の比較を完了し、2件の PR を作成しました。

- 実装 `codex/parent-3714-issue-3737-primary` · `b6328478df76c38d2ff50c685550233e587c33ab` [PR #3749](https://github.com/Motoki0705/tennis-lab/pull/3749)
- 実測記録 `codex/parent-3714-issue-3737-knowledge` · `a74427514d33968d8f890e33beb266bc61e39f8b` [PR #3750](https://github.com/Motoki0705/tennis-lab/pull/3750)

### 明治 V6 の結果

既定の閾値90%・70%・10件で、予測の出典別に方針を導出しました。主な `relax` 群はレビュー済み構成の A/B 割当（train 164/164、val 38/38）と、Auto のルールによる接触種別（train 350/354、val 94/95）です。 [群ごとの件数・正解率・判定](https://github.com/Motoki0705/tennis-lab/blob/a74427514d33968d8f890e33beb266bc61e39f8b/knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/README.md#採用数と誤り数)

| 構成 | split | 厳格 採用／誤り | 教師 採用／誤り | 実用 採用／誤り |
|---|---|---:|---:|---:|
| reviewed_sequence | train | 2,780／2 | 2,954／2 | 2,978／4 |
| reviewed_sequence | val | 699／0 | 737／0 | 752／2 |
| Auto | train | 1,845／5 | 2,368／9 | 2,371／10 |
| Auto | val | 494／1 | 647／2 | 647／2 |

誤り数は独立参照と照合できた範囲です。厳格の読み出しは両構成の確定全6,897件と一致し、統計の全10,060セルは先行版とバイト一致しました。上流の採用で記録上のブロッカーがすべて揃う下流の保留は、Auto の接触細分類が train 523件・val 153件、レビュー済み構成の実用のサーブ番号が val 2件でした。 [事実の種類別の全件表](https://github.com/Motoki0705/tennis-lab/blob/a74427514d33968d8f890e33beb266bc61e39f8b/knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/admitted-train-val.csv)

### 追加予測と #3694

| 項目 | 確認結果 |
|---|---|
| A/B 未割当 | train 174件・val 38件に予測を追加。独立照合した202件がすべて一致 |
| ペア保留 | 165区間を記録。train の観測不足は92区間・412フレーム。予備集計の90区間・408フレームとの差の由来は未特定 |
| サーブ GT | 番号は train 7件・val 1件、結果は train 3件・val 1件に予測を追加。独立参照は未確定で、方針上は保留 |
| 終了原因 QA | 過去の除外14件のうち現行 QA は8件を出題。`clip_006` は人間確認の食い違いで保留 |

サービスボックスの着弾判定も train 2件・val 1件に追加し、照合できた各1件が一致しました。 [#3694 の記録別一覧](https://github.com/Motoki0705/tennis-lab/blob/a74427514d33968d8f890e33beb266bc61e39f8b/knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/issue-3694-records.csv)

### 出力と検証

| 構成 | 方針 SHA-256 | 比較 JSON SHA-256 |
|---|---|---|
| reviewed_sequence | `74a1cb77ba3fa445bd4349a80cde7fa33b536bc5310189cb56488e4cbd15b10c` | `664bce82a1eefc773ee905f5a3909d35ae18cbcf47ce0ba28f37506597b0817a` |
| Auto | `4ae98a39ba15801272470336c54ff1f384003b2b5e9492683136060606328d66` | `c3bfb3d097cddbd720541387f2a1ee68cc2e4083b83c907a7834e7b7714322d5` |

両方針は再導出でバイト一致しました。場面 JSON は既存の台帳 ID と描画データを保持し、各記録に方針の判定を追加しています。 [ローカル出力](https://github.com/Motoki0705/tennis-lab/blob/b6328478df76c38d2ff50c685550233e587c33ab/outputs/issue-3737) · [全出力の SHA-256](https://github.com/Motoki0705/tennis-lab/blob/a74427514d33968d8f890e33beb266bc61e39f8b/knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/receipts.json)

対象62件、Analytics・PostgreSQL・DB-QA 回帰857件、push 前の規約検査289件が通過しました。Ruff、mypy、pre-commit、`kg_validate.py`、`kg_repro_paths.py` も通過しました。明治 V6 の test 11本は件数のみです。方針 SHA-256 を指定した一度限りの採点と再採点の拒否は合成 fixture で検証済みで、実データの採点は閾値の人間確認後です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3749,"head":"b6328478df76c38d2ff50c685550233e587c33ab","verification":[{"status":"passed","summary":"対象62件、Analytics・PostgreSQL・DB-QA回帰857件、push前の規約検査289件、Ruff・mypy・pre-commitに合格"},{"status":"passed","summary":"V6両構成で方針をバイト再現。厳格6,897件と統計10,060セルが一致。test実データは件数のみ"},{"status":"passed","summary":"記録PR #3750 の完全HEAD a74427514d33968d8f890e33beb266bc61e39f8b でkg_validateとkg_repro_pathsに合格"}]}