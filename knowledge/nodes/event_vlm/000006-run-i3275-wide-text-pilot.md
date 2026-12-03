---
id: run-i3275-wide-text-pilot
type: run
task: event_vlm
sequence: 6
recorded_at: '2026-12-03'
title: 広いテニス本文の取得・自動選別と群監査
issue: 3275
provider: codex
date: '2026-12-03'
status: failed
summary_impact: none
config:
  corpus_version: wide-3275-pilot
  population_stage: pilot-v1
  qwen_tokenizer_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  seed: 3275-wide-text-v1
  audit_model: gpt-6.2-sol
  audit_effort: max
  audit_parallel: 4
metrics:
  extracted_sections: 11596
  candidate_train_tokens: 399999
  comparison_primary_sections: 854
  comparison_recheck_sections: 100
  comparison_determinate_candidate_groups: 128
  comparison_major_groups: 101
  observed_pass_train_tokens: 9292
  accepted_train_tokens: 0
  audit_codex_invocations: 23
  audit_codex_input_tokens: 13990340
  audit_codex_uncached_input_tokens: 1860932
  audit_codex_output_tokens: 385118
  audit_wall_seconds: 3430.818
artifacts:
  run_dir: knowledge/runs/run-i3275-wide-text-pilot
repro:
  commit: d12eb0ae8629d624762b2c1dd4a84bd1495167c9
  command: |-
    wide_stage=data/tennis_domain_corpus/.private/wide-3275-pilot/pilot-v1
    .venv/bin/python -m src.tasks.event_vlm.domain_corpus.wide_review run \
      --plan "$wide_stage/review-comparison/review-plan.json" \
      --registration knowledge/runs/run-i3275-wide-text-pilot/comparison-registration.json \
      --draw "$wide_stage/audit-comparison-draw.json" --parallel 4
parents:
- run-i3145-tennis-domain-corpus-collection
---

事前登録した群の初回監査で、硬式・ソフトそれぞれの日英4層で重大欠陥を検出した。層の受入前に確かめたtrain本文は26群・9,292 tokenで、受入済みtrain本文は0 tokenだった。受入監査に進む条件を満たさず、10万tokenのpilot到達点は未達。 [#3275](https://github.com/Motoki0705/tennis-lab/issues/3275) · [設計の受入条件](../../../src/tasks/event_vlm/domain_corpus/DESIGN.md#規模費用とレビューの終了条件)

## 取得と自動選別

Wikipediaは日本語20261201・英語20261101の公式ダンプで、CC BY-SAの版を固定した。カテゴリ表の取得がタイムアウトしたため、公式multistreamの題名索引と記事内カテゴリを使い、本文は対応するHTTP Rangeで取得した。日本語は403索引項目から294記事、英語は5,553項目から2,353記事。除外は名前空間とリダイレクト。記事manifestの最終保留は0件だった。Europe PMCのCC BY検索枠52本から48本を固定抽出し、48本をPMC OAIの章節とライセンスで照合した。既存の `expanded-3145-v2` では119資料中、条件を満たして選定済みの27資料の章節原文を再利用した。先行判定の保留60、除外27、選定章節を持たない5資料は内訳を保存した。 [取得と選別の実測](../../runs/run-i3275-wide-text-pilot/intake-metrics.json) · [既存収集版](000002-run-i3145-tennis-domain-corpus-collection.md)

取得器の台帳上の本文・索引等の受信は1,663,449,116 bytes、失敗時の予約を含む計上量は1,734,191,978 bytes。判定前の版の保存量は2,176,727,538 bytesだった。日本語・英語ダンプ取得の最終再開はそれぞれ1,643.809秒と6,261.101秒。通信エラーなどで保留した取得試行74件を台帳に保持し、再開分も取得日時、利用条件、robots判定、SHA-256を照合した。 [取得台帳の集計](../../runs/run-i3275-wide-text-pilot/intake-metrics.json)

2,510原資料群・11,596節を日英別の規則で処理した。採用候補990節、保留2,701、除外2,342、プレーの説明を含まない別保管5,563節（847,842 token）。Wikipediaは日英ごとに規則、技術・打法、用具、戦術、大会・試合、選手、その他の分類で本文量を集計した。論文から抽出した679節のうち311節を採用候補にした。評価隔離の索引には明治4カメラと既知SFT評価の計94クリップ、3,542資産ハッシュ、GT 44件、照合用の参照1,121節、SFT評価1,512例、先行版holdout 15節を入れた。独立した明治val/test教師ファイルは入力に0件だった。 [経路・理由・分類ごとの内訳](../../runs/run-i3275-wide-text-pilot/intake-metrics.json) · [評価入力](../../runs/run-i3275-wide-text-pilot/inputs.json)

| 層 | 抽出群／本文token | 容量制限前のtrain候補token | 容量制限後のtrain候補群／token | 初回監査の全節通過train群／token | 受入済みtrain群／token |
| --- | --- | ---: | --- | --- | --- |
| 硬式・日本語 | 271／425,234 | 108,996 | 52／108,996 | 6／1,448 | 0／0 |
| 硬式・英語 | 2,324／1,188,690 | 322,618 | 211／261,517 | 19／7,172 | 0／0 |
| ソフト・日本語 | 37／30,283 | 10,928 | 7／10,928 | 1／672 | 0／0 |
| ソフト・英語 | 74／37,297 | 18,558 | 6／18,558 | 0／0 | 0／0 |
| 言語・競技未確定 | 768／84,893 | 0 | 0／0 | — | — |

本文量は固定Qwen3.5-4B tokenizerで数えた。翻訳等で同一原資料群が複数層に現れるため、全体の群数は重複を除いて集計した。割付は原資料群単位の仮splitで、40万tokenの上限で硬式英語の131節を保留した。 [母集団の登録](../../runs/run-i3275-wide-text-pilot/comparison-registration.json)

## 群単位の初回監査

初回判定854節と独立再判定100節を、事前登録した標本どおりに照合した。次の表は (a) 判定どおりの集計。実行時は関連不足も `major` の対象にし、群内の一節以上に `major` があれば1群と数えた。片側95% Clopper–Pearson上限は判定可能群を分母にした。両ソフト層と日本語硬式の採用候補は全群が抽出対象で、未判定は日本語硬式1群と英語硬式2群。高リスク群は全数確認し、標本との重複を含む。再判定の一致群は、群内で判定と理由がすべて一致した場合に数えた。 [抽出と判定の計画](../../runs/run-i3275-wide-text-pilot/audit-plan.md) · [監査集計](../../runs/run-i3275-wide-text-pilot/comparison-metrics.json)

| 層 | 採用標本／母集団 | 重大欠陥／判定可 | 重大欠陥率の片側95%上限 | 高リスク欠陥／判定可／全数 | 除外側の取りこぼし／判定可 | 再判定の一致群 |
| --- | --- | --- | ---: | --- | --- | --- |
| 硬式・日本語 | 56／56 | 49／55 | 95.1% | 6／7／8 | 7／23（30.4%） | 3／8 |
| 硬式・英語 | 59／236 | 37／57 | 75.4% | 19／21／22 | 7／24（29.2%） | 5／10 |
| ソフト・日本語 | 8／8 | 7／8 | 99.4% | 6／7／7 | 11／23（47.8%） | 2／3 |
| ソフト・英語 | 8／8 | 8／8 | 100% | 5／5／5 | 0／24（0%） | 2／3 |
| 言語・競技未確定 | — | — | — | — | 1／24（4.2%） | 3／3 |

初回判定で重大とした296節のうち158節にプレーとの関連不足、63節にプレー上の事実誤り、57節に抽出・文脈、43節に不要な識別情報、31節に競技・言語、29節に規則版・適用範囲、5節に権利・来歴の指摘があった。理由は複数計上できる。除外側の日本語ソフトでは17節・3,924 tokenのtrain候補に回収余地があると判定した。該当群の選別理由と原典を再確認するための候補量で、図表や規則版に依存する部分も含む。 [理由別の件数と信頼上限](../../runs/run-i3275-wide-text-pilot/comparison-metrics.json)

### 重大欠陥の再集計と節の合否一致

採用候補の関連不足を `major` として記録したため、(a) は事前登録の重大欠陥より範囲が広い。(b) は権利・来歴、評価隔離、競技・版の取り違え、条件を歪める抽出、事実誤り、不要な個人識別情報を数えた。(c) は (b) から不要な個人識別情報を除いた。各定義で、該当する欠陥がなく未確認の節が残る群は分母から外した。(c) のソフト日本語では、この扱いで判定可能群が8群から7群になった。どの定義でも4層すべてに欠陥が残り、重大欠陥0群の受入水準には届かなかった。 [再集計手順](../../runs/run-i3275-wide-text-pilot/comparison-recount.md)

| 層 | (b) 欠陥群／判定可 | (b) 片側95%上限 | (c) 欠陥群／判定可 | (c) 片側95%上限 |
| --- | ---: | ---: | ---: | ---: |
| 硬式・日本語 | 17／55 | 42.68% | 16／55 | 40.77% |
| 硬式・英語 | 25／57 | 55.59% | 21／57 | 48.57% |
| ソフト・日本語 | 6／8 | 95.36% | 4／7 | 87.12% |
| ソフト・英語 | 5／8 | 88.89% | 5／8 | 88.89% |

採用候補で独立に再判定した47節のうち、どちらかの判定が未確認だった4節を除くと、43節中40節で合否が一致した（93.02%）。初回 `major` から再判定 `pass` が2節、初回 `pass` から再判定 `major` が1節だった。 [再集計手順](../../runs/run-i3275-wide-text-pilot/comparison-recount.md)

## 実測費用と20万tokenの見積もり

| 層 | Codex回数 | 入力（キャッシュ込み） | キャッシュ除外入力 | 出力 | worker経過秒の合計 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 硬式・日本語 | 8 | 5,745,006 | 775,918 | 134,742 | 3,063.2 |
| 硬式・英語 | 7 | 4,906,576 | 606,544 | 156,440 | 3,565.3 |
| ソフト・日本語 | 3 | 1,564,069 | 219,557 | 44,682 | 979.5 |
| ソフト・英語 | 3 | 1,300,963 | 172,771 | 34,080 | 786.2 |
| 言語・競技未確定 | 2 | 473,726 | 86,142 | 15,174 | 332.2 |
| 全体 | 23 | 13,990,340 | 1,860,932 | 385,118 | 8,726.5 |

並列4の実時間は3,430.818秒。現在の候補量で20万tokenに届くには、候補本文の50%以上が受入条件を満たす必要がある。受入が0 tokenなので、20万tokenの受入費用は現時点では算定できない。初回監査で全節を通過した9,292 token当たりの観測費用を単純比例させた場合、20万token相当は入力3.01億、キャッシュ除外入力4,005万、出力829万 token、実時間約20.5時間。原資料群の構成と通過率を固定した参考値で、層の受入を含む見積もりには品質改善後の再計測が要る。日本語ソフトは全train候補群で直接確認できた量が672 tokenで、回収可能と判定した除外本文の再選別と独立出典の追加が候補になる。 [費用の実測と試算条件](../../runs/run-i3275-wide-text-pilot/comparison-metrics.json)

観測した通過本文1,000 token当たりのキャッシュ除外入力は、硬式日本語535,855、硬式英語84,571、ソフト日本語326,722 token。ソフト英語は全節通過のtrain群が0件で、本文当たりの費用は算出できない。4層の配分を固定した見積もりには、各層の通過率と候補量の再測定が必要になる。 [層別の費用と本文量](../../runs/run-i3275-wide-text-pilot/comparison-metrics.json)

本体、取得・評価照合・判定の詳細は `data/tennis_domain_corpus/.private/wide-3275-pilot/` に保管した。初回比較の結果SHA-256は `89d5a9d15d464cb59409b8b173b26d66a597498a1986aa43f1e462760b27ffdc`。登録と母集団を照合し、23件の実行結果から層別判定とtoken費用が再集計できることを確認した。approved行は0件。 [比較結果と再現のハッシュ](../../runs/run-i3275-wide-text-pilot/comparison-metrics.json)

`repro` 欄に監査実行時のコミットとコマンドを保存した。現行版の実行入口は `scripts.analysis.wide_domain_corpus`。 [現行版の実行手順](../../../src/tasks/event_vlm/domain_corpus/README.md#広い本文のpilot)

## 正式レビュー後の照合

- 固定SFT manifestから評価の系譜を加えた。Webの原動画18件、整形済みクリップ78件、ラベル78件のハッシュと18件の出典URLを索引で確認した。明治の原録画・注釈の系譜も含め、隔離索引の資産ハッシュは3,542件から3,720件、クリップIDは94件から100件になった。保存済みの2,722出典と11,596節を来歴とクリップIDで再照合し、追加の隔離は0件だった。
- 取得receiptと本文ハッシュを照合してPMC OAIの48本を再判定した。48本でCC BYが一意に確認でき、追加の保留は0本だった。
- 保存済みの節と出典・仮splitから、重複除外前の候補を復元して照合した。競技・言語・版・適用年の一致を要件とした後も、`exact_duplicate` の除外は旧結果と同じ3節だった。
- 標本が合格しても全件ゲートが揃うまで承認を停止する。不要な個人情報のゲートがない現在は、標本外の行を含む承認出力でエラーを返すことを結合テストで確認した。

## 結論

DESIGN.mdで事前に定めた終了条件に従い、広い本文の拡張と再監査を保留した。PR #3295 は記録と道具として統合し、#3151の固定対象から広い本文を外して、確認済みの根拠集を先行する。下流の評価で根拠集を文脈に加えても知識が不足すると示された場合に、新しい設計・予算・事前登録で再開する。 [設計の終了条件](../../../src/tasks/event_vlm/domain_corpus/DESIGN.md#規模費用とレビューの終了条件) · [親の判断](https://github.com/Motoki0705/tennis-lab/issues/3275#issuecomment-7356836869)
