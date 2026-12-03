# テニス知識コーパスの改修記録（草稿）

[2回目の改修 `curated-3149-r2`](round-2/README.md) に、round 2の裁定を受けた差分と固定48件の対応を記録した。

2026-12-03に `expanded-3145-v2` から `curated-3149-r1` を作成した。独立再審査に渡す候補版で、#3149 の終了判断は親が行う。モデル重みを使うCPTと下流効果は未検証。 [round 1の採否](https://github.com/Motoki0705/tennis-lab/issues/3149#issuecomment-7343024625) · [旧版の整備記録](../../nodes/event_vlm/000003-run-i3146-tennis-domain-corpus-curation.md)

109の選定train章節を原典と照合し、条件503件・例外273件を草稿作成前に固定した。round 1由来の既知300項目すべてを台帳に結び、82章節の未確認箇所と理由も保存した。台帳のSHA-256は `c692433da7ffaa533016365b0076a1ee3fc13997f36a541d08d06b59fc016164`。全9バッチに審査の記録がある。費用制限後の集中審査では、全自然候補と優先した知識・教材に判定を付けた。対象外の候補は除外した。

| 対応 | 実装と検証 |
| --- | --- |
| 案1 出典の条件・例外を先に固定 | `source_inventory.inventory_entries`。 `test_inventory_requires_every_section_and_known_fact_before_drafting` |
| 案6 抜粋と教材ラベルの成立条件 | `excerpt_requirements`、`curation_release.apply_review`。 `test_excerpts_cannot_drop_conditions_established_before_a_claim`、`test_sentence_positives_are_checked_instead_of_inheriting_both_item_labels` |
| 案7 研究の適用範囲 | `curation_scope.inventory_scope_failure` と計画の研究別の根拠範囲。 `test_study_claim_requires_methods_and_results_and_respects_positive_scope` |
| 案5 出典セルと対比例 | `curation_coverage.source_floor_report`、`select_initial_lessons`。 `test_coverage_regression_uses_eligible_exact_locators_and_unchanged_floors`、`test_initial_synthetic_prefers_a_contrast_and_caps_each_parent_family` |
| 案3 用具・入門の資料帰属 | `curation_scope.attributed_heading` と `inventory_scope_failure`。 `test_attributed_intro_keeps_original_context_without_admitting_a_rule` |

## 版別の実測

本文tokenはQwen3.5-4Bで計数した。出典数の指標は同一の34セルに対する、適格な出典へのリンク数である。

| 指標 | 旧N | 新N | 旧M | 新M |
| --- | ---: | ---: | ---: | ---: |
| 行数 | 77 | 45 | 96 | 68 |
| 本文token | 19,536 | 6,910 | 24,025 | 10,835 |
| 原資料群 | 17 | 14 | 17 | 18 |
| 本文に結ぶ知識ID | 35 | 10 | 40 | 29 |
| `D_m` | 1.792 | 1.447 | 1.665 | 2.677 |
| 条件保持 | 202/503 | 87/503 | 208以上/503 | 139/503 |
| 例外保持 | 78/273 | 38/273 | 78以上/273 | 53/273 |
| 出典数を満たす必須セル | 19/34 | 14/34 | 19/34 | 19/34 |
| 重複した知識IDリンク | 25/60 | 5/15 | 59/99 | 15/44 |

旧版の保持は、各自然抜粋に含まれる確定行範囲と、旧Mの合成115文中、既存の独立裁定に本文が一致した26文から再計算した。残る89文の新台帳での個別判定は欠測で、旧Mは下限。新版は採択時の引用と審査結果から保持数を再計算した。正規化完全一致の余分な行と近似・長一致候補は4つの比較対象でともに0。#3256 の `measure_release` へ、旧版はv1で読み戻した行、新版はv2で読み戻した行と各viewの来歴を渡し、本文token・知識密度・出典数を再現した。正確性と教材品質は独立再審査の対象。

新版の知識層は36 ID（旧版48）。Nの自然45行をMも参照し、Mでは23行に含まれる76の合成例を追加した。合成は29親系列、系列ごとに1〜3例。親IDを複数持つ1例があるため系列への対応は延べ77件。実測合成比はM1・M2・M4が3,925/10,835（36.225%）、M3が4,091/11,262。全68行が `approved` と `full_gate`。自然文は `verified_knowledge`、合成は `synthetic`。Meijiの固定文字列1,121件とholdout 4資料を使い、採用候補68行の行単位の照合で該当0件。 [層別設計](../../../src/tasks/event_vlm/domain_corpus/DESIGN.md#用途別の受入) · [広い本文の採否](https://github.com/Motoki0705/tennis-lab/issues/3275#issuecomment-7356836869)

収集時の基準で21セルが出典数を満たした。新Mは硬式の `bounce` と `equipment_court` の本文上の出典数が不足。新Nではさらに硬式の `groundstroke_forehand`、`volley_forehand`、`volley_backhand`、`smash` とソフトの `equipment_court` が不足した。Tennis Canadaの対象箇所と東京都の入門を審査候補に戻した。東京都の用具と二度バウンドは出典に帰属させた知識例で扱い、着地と版に基づく規則判断は保留した。

## 審査と費用

| 対象 | 審査済み 件／候補token | 審査済みのうち却下 件／候補token | 未審査で除外 件／候補token |
| --- | ---: | ---: | ---: |
| 知識項目 | 59／14,531 | 23／5,419 | 9／1,861 |
| 自然抜粋 | 104／25,777 | 59／18,880 | 0／0 |
| 合成例（文） | 223／10,975 | 147／7,279 | 45／1,995 |

自然の規則版未確定5候補（3,154 token）は入力段階で保留した。候補tokenは、知識項目の説明、自然文の指定範囲（指定なしでは選定章節）、合成の文とcueを計数した。帰属見出しと教材の整形を含む保存したshardの本文tokenは版別の表に示した。自然文の主な除外は成立条件・例外の欠落17件、研究の方法または結果の不足10件。合成は未審査45件、根拠・知識アンカー不成立31件、親系列の例数上限21件、規則版・範囲不一致11件、正例・対比の不一致6件。その他の理由と採否・候補tokenの内訳は保存済みの除外記録と [計測JSON](measurements.json) で追跡できる。

内部Codexは27起動、cache込み入力18,764,621、cache除外入力2,202,317、出力808,432 token。追加承認は草稿済みの最後の審査1件に限定し、その実測出力は19,130 token。出力上限920,000と、入力上限30,000,000・cache除外3,000,000に収まった。調整セッションは実行レシートと別集計とする。

## 新規収集

第2段の新規取得は0件。追加予算の使途は草稿済みバッチの審査で、親の今回の指示に従い収集版 `expanded-3145-v2` を使った。

- 観測不能の候補はDuらの硬式論文（round 1でCC BYを記録）と小山らのソフト論文（リポジトリの規約・robotsの確認が残る）。 [硬式](https://doi.org/10.1371/journal.pone.0335558) · [ソフト](https://kindai.repo.nii.ac.jp/record/23891/files/AA12315376-20230315-0029.pdf)
- 補助資料はUGA PEDBのRules・Equipment・Volley（自著のCC BY部分）、Oak National Academyの下手からの開始練習（自著のOGL部分）、ITF Coaching & Sport Science Reviewのボレー解説（対象論文・図表の許諾確認が残る）。 [UGA](https://open.online.uga.edu/tennis/) · [Oak](https://www.thenational.academy/teachers/lessons/controlling-the-game-from-the-serve) · [ITF Coaching & Sport Science Review](https://www.itfcoachingreview.com/index.php/journal/article/download/405/1421)
- JSTAの改訂告知・審判資料は取得条件と対象版の確認が残る。Tennis Canadaの2026年版は書面許可、USTA・ATPは個人利用制限、World TennisのITF Rules PDFは人間判断で除外した。 [JSTA](https://jsta.or.jp/judge_tech/) · [Tennis Canada](https://www.tenniscanada.com/resources-hub/rules-of-the-court) · [round 1の採否](https://github.com/Motoki0705/tennis-lab/issues/3149#issuecomment-7343024625)

## 再現と引き渡し

[計画](plan.json) と [新版のmanifest SHA-256](manifest-pins.json) を固定した。 [旧版のmanifest SHA-256](baseline-pins.json)

```bash
export PYTHONPATH=".${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python -m scripts.analysis.curate_domain_corpus release \
  --plan knowledge/runs/run-i3149-domain-corpus-fix/plan.json \
  --source-version expanded-3145-v2 \
  --selection-sha256 40126d482f3137d4096cc344f8f91a07adcec2224e175cbd583a93ecb681defe \
  --collection-manifest-sha256 9329fc8fb3e8e620725bd8bd1888800dec9619fb403d9a98432aae4ad21a8718 \
  --hub-cache "$TENNIS_VLM_HUB_CACHE"
.venv/bin/python knowledge/runs/run-i3149-domain-corpus-fix/measure.py --hub-cache "$TENNIS_VLM_HUB_CACHE"
```

再現には固定の収集済み原本・台帳・草稿・審査レシートと4 tokenizerのcacheを使う。原本、知識本文、学習shard、個別審査と未確認箇所は所有者専用領域に保存した。v2のM用入力は `m-manifest.json` の `shards` 全件。各文の正例と対比は `row_provenance` の文ごとの記録を読む。 [整備の入口](../../../src/tasks/event_vlm/domain_corpus/README.md#出典付き教材とn版m版)
