# テニス知識コーパスの2回目の改修

2026-12-03に `expanded-3145-v2` を使い、`curated-3149-r2` を固定した。学習入力のN・Mは `domain_corpus.training.v2`。この版をround 3の独立再審査に渡す。 [親の採否](https://github.com/Motoki0705/tennis-lab/issues/3149#issuecomment-7360244428) · [round 2の記録](https://github.com/Motoki0705/tennis-lab/pull/3256) · [r1の改修記録](../README.md)

| 親の指示 | 対応と検証 |
| --- | --- |
| 1 研究の計測範囲とV4 | `claim_audit.claim_proof_failure` が本文に試験対象・条件と範囲の記載を求め、V4正例をポイント内と接地の根拠に結ぶ。硬式シングルスの方向集計ではグラウンドストロークに範囲を絞った。Hadiの送球試技を扱う採用3例はV4正例なし。`test_direction_measurement_retains_its_groundstroke_denominator`、`test_coach_fed_trial_cannot_create_an_in_point_v4_positive`、`test_groundstroke_positive_requires_source_point_and_bounce_evidence` |
| 2 図表と保留 | 選定済みの図表locator、利用根拠、原文SHA-256が揃う場合に図表を根拠にできる。確認できた図表は0件。`select_initial_lessons` は同じ問いについて手掛かりで決まる例と決まらない例を対で扱い、4組を採用した。Takasagoの比較では1例を採用し、当該出典で一対を揃えることは未了。`test_graphic_dependency_requires_selected_locator_hash_and_rights`、`test_abstention_needs_visible_cues_and_both_outcomes_of_a_pair` |
| 3 抜粋と台帳 | `curation_revision.prepare_revision` が出典箇所を候補に戻し、`extend_source_inventory` が条件と例外を元のlocator・欄に補う。`curation_release._natural_fact_failure` が採用範囲との対応を点検する。`test_missing_inventory_fact_is_reregistered_at_the_right_field_and_locator`、`test_natural_pass_needs_audited_body_and_spans_for_supplemented_facts`、`test_coverage_regression_uses_eligible_exact_locators_and_unchanged_floors` |
| 4 合成の未達例 | r1の採用教材を全親系列で見直した。r1で全ゲート未達の6例と、必要事項の保持が未達の19例は、r2の採用例に本文完全一致0件。再審査の採否、文番号、根拠が競合した候補は保留した。`test_revised_review_quarantines_conflicting_checks_and_both_sentence_numbers`、`test_initial_synthetic_prefers_a_contrast_and_caps_each_parent_family` |
| 5 自然抜粋の全件点検 | 採用35行すべてで、権利・来歴、評価隔離、split、競技・版、出典との一致、不要な個人情報を出典付きで記録した。`test_natural_pass_needs_audited_body_and_spans_for_supplemented_facts`、`test_known_sft_eval_requires_pinned_partitions_and_excludes_training_rows` |
| 6 条件付き新規収集 | 0出典。既存の収集版で同じ出典数・版の基準を使った。既存取得器の関連テスト `test_collect_quarantines_unreviewed_rights_without_request`、`test_collect_stops_on_disallow_or_uninterpretable_robots` |

自然抜粋35行と合成56文の出典・本文に対する証拠は、非公開の `curation/claim-audit.json` に保存した。SHA-256は `d41bcd3104306423e63ee545f83e9a56cf03c9785c506c91bc917fd33349a4c9`。評価隔離は固定文字列1,121件とholdout 4資料に対して、候補55行で一致0件。全55行に `approved` と `full_gate` を記録した。

## 版別の実測

同じQwen3.5-4B tokenizerと[レビュアーの集計関数](https://github.com/Motoki0705/tennis-lab/blob/1262d88cadce9288f510538f34ae5132a418f269/src/tasks/event_vlm/domain_corpus/review_release.py)で、保存した2版の本文・出典リンクを再集計した。出典数は両版とも同じ34セルで比較した。 [計測JSON](measurements.json)

| 指標 | r1 N | r2 N | r1 M | r2 M |
| --- | ---: | ---: | ---: | ---: |
| 本文の行数 | 45 | 35 | 68 | 55 |
| 本文token | 6,910 | 5,652 | 10,835 | 8,596 |
| 本文に結ぶ知識ID | 10 | 11 | 29 | 23 |
| `D_m` | 1.447 | 1.946 | 2.677 | 2.676 |
| 出典数を満たす必須セル | 14/34 | 11/34 | 19/34 | 17/34 |
| 版ごとの台帳に対する条件保持 | 87/503 | 75/537 | 139/503 | 122/537 |
| 版ごとの台帳に対する例外保持 | 38/273 | 31/291 | 53/273 | 42/291 |
| 重複した知識IDリンク | 5/15 | 2/13 | 15/44 | 12/35 |

知識層は36→27 ID。正規化完全一致の余分な行と近似・長一致の候補は両版の各viewで0件。MはNの自然行を共有する。合成は29→21親系列、76→56例、23→20行。r2の系列あたりの例数は、1例が3系列、3例が18系列。1例が複数系列に属する。r2の合成比はM1・M2・M4で2,944/8,596（34.248%）、M3で3,106/8,900（34.899%）。 [層別設計](../../../../src/tasks/event_vlm/domain_corpus/DESIGN.md#用途別の受入)

round 2で指摘された台帳の欠落は、条件35→0出現、例外18→0出現。重複する条件1出現を含むため、追加は条件34・例外18項目。既存109章節のうち、未確認箇所を持つ82章節の範囲と理由は非公開台帳に残る。r2の台帳SHA-256は `f007db9abf80a371d9ca8b2a68569e2e60b921f6785a754f5414c45ec5fb3d2a`。同じr2台帳の分母で照合すると、r1で保持の証拠があるのは条件N 95/537・M 159/537、例外N 40/291・M 59/291。r1は固定済みの来歴と、round 2で個別に保持を確認できた箇所だけを分子に含む下限。r2の全数についてはround 3が独立に裁定する。

固定48件のうち、r1で対応した18件に対しr2は8件。r1で欠けた30件から、UNNESの方法・測定条件の自然抜粋1件を復元した。対応が得られなかった自然15件のうち、4件は選定範囲で単独の主張を支えられず除外し、11件は抜粋の必要条件・研究範囲・図表依存の点検で保留した。合成25件は同じ主張を担う一意の対応が得られなかった。同じlocatorにある別教材と、候補を外した理由を対応表に記録した。 [固定48件の対応表](fixed-48.md)

前回後退したNの5セルでは、ソフトの用具が1→2群で必要数に戻った。硬式はフォアストロークが1→0群、フォア・バックのボレーが各0→0群、スマッシュが1→1群で必要数を下回る。旧抜粋候補の独立性、計測範囲、成立条件を照合した結果とlocatorを計測JSONに残した。r2でほかに不足したセルを含め、出典数の総数はN・Mとも減少した。固定標本の正確性、全数の教材品質、終了判断は独立再審査に残る。

## 審査内訳と費用

| 対象 | 審査済み 件／候補token | うち却下または保留 件／候補token | 判定なしで除外 件／候補token |
| --- | ---: | ---: | ---: |
| 知識項目 | 49／12,260 | 22／5,688 | 3／620 |
| 自然抜粋 | 104／27,650 | 69／22,026 | 0／0 |
| 合成例 | 167／8,823 | 111／6,049 | 17／880 |

自然は規則版未確定5候補（3,154 token）を入力で保留した。候補tokenは自然の指定抜粋範囲、知識本文、合成本文と観測cue。保存した学習shardには帰属や教材の書式が加わる。自然の主な除外は条件・例外の不足21、研究の方法・結果の裏付け不足11、規則版未確定5、図表の選定・権利未確認3。合成は出典・知識アンカー不成立34、審査競合19、判定なし17、親系列ごとの例数上限15。2バッチに現れた競合で、知識4項目と合成19文を保留し、29章節の独立した審査記録を再利用した。 [件数と理由](measurements.json)

内部Codexは18起動。入力13,009,604 token（キャッシュ外1,490,244）、出力580,164 token。出力上限600,000までの残りは19,836 tokenで、次の審査の予約45,000 tokenを下回った。調整セッションの使用量はPRの実行証拠に別記した。 [実装PR](https://github.com/Motoki0705/tennis-lab/pull/3298)

## 第2段と残る出典不足

新規の取得・採用は0件。既存版の審査を優先し、追加出典の審査予算を確保できなかった。前回の候補と今回の見送り理由を残した。 [候補の原典と利用条件](../README.md#新規収集)

| 候補 | 見送り理由 |
| --- | --- |
| Duらの硬式映像研究、UGA PEDB『Tennis』、Oak National Academyの開始教材 | 掲載テキストの利用条件は前回整理済み。今回の新規取得、出典の適格性、章節の審査は未実施 |
| 小山らのソフト映像研究、ITF Coaching & Sport Science Reviewのボレー、JSTAの改訂告知・審判資料 | 規約・robots、図表の権利または適用版の確認が残る |
| Tennis Canada 2026 Cases and Decisions、USTA、ATP、ITF Rules PDF | 親が除外した対象。順に書面許可、個人利用条件、個人利用条件、採否判断による除外 |

収集側の未達は13セルで、出典0が5、必要な2群のうち1群が3、版未確定が5。出典0はソフト `unknown`、硬式 `serve_underhand`・`volley_center`・`service_let`・`unknown`。出典1群は硬式 `net_in`・`net_fault`・`rules_progress`。版未確定はソフト `service_let`・`net_in`・`net_fault`・`bounce`・`rules_progress`。収集側の分類と、本文の出典リンクで測るN・Mの不足は計測JSONのセル別結果に記録した。モデル重みを使うCPTと下流効果は未検証。

## 再現と引き渡し

次の入口は保存した原本・台帳・草稿・審査レシートと、固定した4 tokenizerのcacheを使う。round 2の独立裁定、元版、収集版のSHA-256は計画に記録した。 [計画](plan.json) · [r2のmanifest SHA-256](manifest-pins.json) · [r1のmanifest SHA-256](../manifest-pins.json)

```bash
.venv/bin/python -m scripts.analysis.curate_domain_corpus release \
  --plan knowledge/runs/run-i3149-domain-corpus-fix/round-2/plan.json \
  --source-version expanded-3145-v2 \
  --selection-sha256 40126d482f3137d4096cc344f8f91a07adcec2224e175cbd583a93ecb681defe \
  --collection-manifest-sha256 9329fc8fb3e8e620725bd8bd1888800dec9619fb403d9a98432aae4ad21a8718 \
  --hub-cache "$TENNIS_VLM_HUB_CACHE"
```
