`curated-3149-r2` を固定し、同じブランチ `codex/parent-2750-issue-3149-fixer` で [PR #3298](https://github.com/Motoki0705/tennis-lab/pull/3298) をreadyのまま更新しました。HEADは `96a3f869784e2f382bac40e5abf1a56b4e0293b9`。改修コミットは `5cedf7bcd8f04eade292c4a1172dc819d6556b55`、審査判定の競合対策は `ec0d540846c9678aa7bdf42eb82a69d5a9412998` です。

pre-commitのruff・mypy、関連pytest 145件（追加回帰8件、7.54秒）、push前規約テスト223件（全体313.39秒）が通過しました。r2の再構築で6 manifestのSHA-256が一致し、r1の6 manifestも既存の値と一致しました。 [起動済みのPR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47006409347)

| r2のmanifest | SHA-256 |
| --- | --- |
| `clean-manifest.json` | `057625c7b42bd48d5c4d1901f9ef778cc050cc25581844dacde74920c22fb754` |
| `knowledge-manifest.json` | `aafeaae9929a2e2bbbd28f5b5bd3ee817098f478badf56cb43d4e9b3876b1c9d` |
| `n-manifest.json` | `ae2ceb9cc713a4f7f6c0c3c615a2a9dc8544b0ced2ea8e25c9da82705ce3a31e` |
| `m-manifest.json` | `aa713482fba36b5ac36cc31a7db3cd88e7e11f953cf9502644d9573c4156e29a` |
| `training-manifest.json` | `16d062384ce2e40b5c7fe5f74c67f2f14073b80f7b597b3ed7ac7052c8c4d3ca` |
| `release-manifest.json` | `d479a36aea90a880be5955e27bab682fa08d5d11dffde2552d3c7d820d573edc` |

| 指標 | Nのr1 → r2 | Mのr1 → r2 |
| --- | ---: | ---: |
| 行数 | 45 → 35 | 68 → 55 |
| Qwen本文token | 6,910 → 5,652 | 10,835 → 8,596 |
| 本文に結ぶ知識ID | 10 → 11 | 29 → 23 |
| `D_m` | 1.447 → 1.946 | 2.677 → 2.676 |
| 出典数を満たす必須セル | 14/34 → 11/34 | 19/34 → 17/34 |
| 条件保持、r2台帳で照合 | 95/537 → 75/537 | 159/537 → 122/537 |
| 例外保持、r2台帳で照合 | 40/291 → 31/291 | 59/291 → 42/291 |

保持のr1値は確認済みの下限です。round 2で指摘された台帳の欠落は条件35→0出現、例外18→0出現。未確認箇所を持つ82章節は引き継ぎました。合成は29→21親系列、76→56例、Qwen本文比率36.225%→34.248%です。Nのソフトテニス用具は必要出典数に戻りました。硬式フォアストローク、両ボレー、スマッシュは未達です。 [版別指標と除外理由](https://github.com/Motoki0705/tennis-lab/blob/96a3f869784e2f382bac40e5abf1a56b4e0293b9/knowledge/runs/run-i3149-domain-corpus-fix/round-2/measurements.json)

| 案 | 対応箇所と主なテスト |
| --- | --- |
| 1 研究範囲・V4 | `claim_audit.claim_proof_failure`。`test_direction_measurement_retains_its_groundstroke_denominator`、`test_coach_fed_trial_cannot_create_an_in_point_v4_positive`、`test_groundstroke_positive_requires_source_point_and_bounce_evidence` |
| 2 図表・保留 | `claim_audit` と `select_initial_lessons`。`test_graphic_dependency_requires_selected_locator_hash_and_rights`、`test_abstention_needs_visible_cues_and_both_outcomes_of_a_pair` |
| 3 抜粋・台帳 | `curation_revision.extend_source_inventory` と `curation_release._natural_fact_failure`。`test_missing_inventory_fact_is_reregistered_at_the_right_field_and_locator`、`test_coverage_regression_uses_eligible_exact_locators_and_unchanged_floors` |
| 4 合成 | `curation_records.read_revision_review` と `select_initial_lessons`。`test_revised_review_quarantines_conflicting_checks_and_both_sentence_numbers`、`test_initial_synthetic_prefers_a_contrast_and_caps_each_parent_family` |
| 5 自然文の全件点検 | `curation_release` が採用35行の点検を `claim-audit.json` に保存。`test_natural_pass_needs_audited_body_and_spans_for_supplemented_facts` |
| 6 条件付き収集 | 取得0件。既存取得器の `test_collect_quarantines_unreviewed_rights_without_request`、`test_collect_stops_on_disallow_or_uninterpretable_robots` を実行 |

固定48件ではr1の対応18件に対しr2は8件で、欠けていたUNNESの自然抜粋を1件復元しました。自然4件は単独で成り立つ根拠を確保できず除外、11件は保留、合成25件は一意の対応を確認できませんでした。判定が競合した知識4項目・合成19文と、判定が得られなかった知識3項目・合成17文を除外しました。Takasagoの同一出典での対比例は未完です。 [固定48件の対応と理由](https://github.com/Motoki0705/tennis-lab/blob/96a3f869784e2f382bac40e5abf1a56b4e0293b9/knowledge/runs/run-i3149-domain-corpus-fix/round-2/fixed-48.md)

第2段ではDuらの研究、UGA、Oakを審査枠不足で見送りました。小山らの研究、ITF Coachingのボレー資料、JSTA資料は利用条件・図表の権利・適用版の確認が残ります。Tennis Canada 2026、USTA、ATP、ITF Rules PDFは親の採否に従い除外しました。収集側に出典0の5セル、1群不足の3セル、版未確定の5セルが残ります。 [候補と不足セルの内訳](https://github.com/Motoki0705/tennis-lab/blob/96a3f869784e2f382bac40e5abf1a56b4e0293b9/knowledge/runs/run-i3149-domain-corpus-fix/round-2/README.md#第2段と残る出典不足)

内部Codexは18起動で入力13,009,604 token（キャッシュ外1,490,244）、出力580,164 token。調整セッションのr2区間はPR更新前の計測で入力22,886,366 token（キャッシュ外795,486）、出力92,565 tokenでした。正確性と教材品質の独立裁定はround 3へ引き継ぎます。CPTの下流効果は未検証です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}