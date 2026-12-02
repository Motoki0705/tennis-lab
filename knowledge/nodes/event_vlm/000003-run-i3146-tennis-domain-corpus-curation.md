---
id: run-i3146-tennis-domain-corpus-curation
type: run
task: event_vlm
sequence: 3
recorded_at: '2026-12-02'
title: テニス知識コーパスの整備とCPT混合版
issue: 3146
provider: codex
date: '2026-12-02'
status: done
summary_impact: none
config:
  input_version: expanded-3145-v2
  curation_version: curated-3146-v2-r1
  selection_sha256: 40126d482f3137d4096cc344f8f91a07adcec2224e175cbd583a93ecb681defe
  collection_manifest_sha256: 9329fc8fb3e8e620725bd8bd1888800dec9619fb403d9a98432aae4ad21a8718
  qwen_tokenizer_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  tokenizers_version: '0.23.1'
metrics:
  clean_sections: 124
  clean_independent_originals: 26
  verified_knowledge_ids: 48
  synthesis_draft_sentences: 190
  synthesis_approved_sentences: 125
  synthesis_released_sentences: 115
  pilot_reused_knowledge_ids: 22
  pilot_reused_released_sentences: 40
  n_natural_rows: 77
  n_qwen_body_tokens: 19536
  n_independent_originals: 17
  n_knowledge_ids: 35
  n_qwen_knowledge_density: 1.79156
  m_natural_rows: 73
  m_synthetic_rows: 23
  m_natural_qwen_body_tokens: 19220
  m_synthetic_qwen_body_tokens: 4805
  m_synthetic_source_originals: 15
  m_independent_originals: 17
  m_knowledge_ids: 40
  m_qwen_knowledge_density: 1.66493
  curation_codex_invocations: 14
  curation_input_tokens: 5336266
  curation_cached_input_tokens: 4400128
  curation_uncached_input_tokens: 936138
  curation_output_tokens: 360803
  curation_worker_seconds: 9314.251
artifacts:
  run_dir: knowledge/runs/run-i3146-tennis-domain-corpus-curation
repro:
  commit: c0d7e125766d16a754dc653d335f661d9fb6626f
  command: >-
    .venv/bin/python -m scripts.analysis.curate_domain_corpus release
    --plan knowledge/runs/run-i3146-tennis-domain-corpus-curation/plan.json
    --source-version expanded-3145-v2
    --selection-sha256 40126d482f3137d4096cc344f8f91a07adcec2224e175cbd583a93ecb681defe
    --collection-manifest-sha256 9329fc8fb3e8e620725bd8bd1888800dec9619fb403d9a98432aae4ad21a8718
    --hub-cache "$TENNIS_VLM_HUB_CACHE"
parents:
- run-i3145-tennis-domain-corpus-collection
- run-event-vlm-input-grid
---

## 整備結果

訂正した収集版を使ってclean・knowledge・training層を生成した。原文・抽出JSON・台帳をハッシュで照合し、HTML・PDFの標準抽出を再実行した。既存OCRは収集時の記録と照合した。定型行19件を除いた124章節を原資料26群に結び、train 22群・dev 2群・test 2群に固定してからtrainの章節を整備した。選定章節では完全一致・近似重複の候補が0対だった。校正は英日それぞれの複製・規則番号違い・版違い・否定違いで行った。複製2対を完全一致として代表化し、規則番号・版・否定が異なる6対は候補として検出して両方を保持した。 [収集版 #3145](000002-run-i3145-tennis-domain-corpus-collection.md) · [整備計画](../../runs/run-i3146-tennis-domain-corpus-curation/plan.json)

明治4カメラのval/test 22クリップ、2,472資産ハッシュ、GT 44ファイルを照合した。短い説明・根拠455件（8〜31文字）を含む1,121件とdev/testの4資料を索引に入れた。変更前のN自然79行、M自然75行・合成24行の120文を、新しい索引で再照合した。引用train章節で裏付けられない重なりは0件だった。修正版の行候補103件も照合し、検出による除外は0件だった。#3142の教師生成はtrain限定で、独立したval/test教師ファイルは0件だった。実データGTの短い文字列と別出典を申告したholdout本文を誤って `pass` にした接続テストで、採択時の拒否を確認した。 [コーパス設計](../../../src/tasks/event_vlm/domain_corpus/DESIGN.md)

## 出典と独立検査

`curated-3146-v1` の規則・打法・用具の試行では22知識IDと教材101文中45文を採用可と判定した。修正版は、各引用の抽出SHA-256、原資料グループのsplit、章節とセル判定を再照合し、知識22 IDとM版の合成40文（8行）を再利用した。試行に由来する自然文はN版34行、M版30行。採用した項目と文に旧版、clean manifestのSHA-256、生成・審査の実行IDを保存した。削除されたTennis Canadaの節を参照していた知識候補2件と教材候補5文は試行時点で不採用だった。残り4バッチの知識26 IDとM版の合成75文は `curated-3146-v2` の審査記録に基づく。

7バッチで生成と検査を別セッションにし、候補190文中125文が独立検査を通過した。正式レビュー後は保存済みの記録を再生した。引用元の規則版と範囲を照合し、LSUの2025年学内大会規則は知識4件に範囲を付けて保存した。Jalaliらの文献は接触前の硬式フォアハンド方向予測に限定した。修正版の除外判断は知識17件、自然文33件、合成68件。追加で外れた自然文2件は、車いすテニスの解説と観察研究の抜粋で、一般規則を裏付ける資格のある引用がなかった。観察研究を親出典に持つ教材1行・5文も、N版の原資料群に対応しなくなったため外れ、M版の採用は115文となった。

新しい `corpus_curation` 設定を含む開発版ランナーと固定Codex CLI 0.172.0を使い、作業ディレクトリ内の検査ファイルを読み、外側のファイルに対して読み取りが拒否されることを実行ログで確認した。過去の候補生成・検査にはこの読み取り制限がなかった。正式レビュー修正時に起動したCodexは短い確認用の1回で、教材・知識項目は追加で生成・審査していない。 [読み取り範囲と実行手順](../../../src/tasks/event_vlm/domain_corpus/README.md#出典付き教材とn版m版)

訂正後の収集判定は34セル中21セル充足、5セルは版未確定、8セルは不足だった。ソフトの `service_let`、`net_in`、`net_fault`、`bounce`、試合進行は版未確定の状態を保存した。硬式の下手サーブ、正面ボレー、サービスレット、ラリーのネットイン・ネットフォルト、判別不能、試合進行と、ソフトの判別不能は不足を維持した。一般規則の採用条件を満たさなかったため、最終shardで規則領域の行は0件だった。 [訂正版の根拠](000002-run-i3145-tennis-domain-corpus-collection.md)

## CPT本文の実測

| 版・種別 | 行数 | 独立原資料 | M1本文token | M2本文token | M3本文token | M4本文token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N 自然文 | 77 | 17 | 19,536 | 19,536 | 19,860 | 19,536 |
| N 合成 | 0 | 0 | 0 | 0 | 0 | 0 |
| M 自然文 | 73 | 17 | 19,220 | 19,220 | 19,526 | 19,220 |
| M 合成 | 23 | 15 | 4,805 | 4,805 | 4,845 | 4,805 |
| M 全体 | 96 | 17 | 24,025 | 24,025 | 24,371 | 24,025 |

両版で同じ原資料17群を使う。M版の合成比率はM1・M2・M4で4,805／24,025（20.000%）、M3で4,845／24,371（19.880%）。特殊tokenを加えず、固定revisionで本文tokenをJSONLから再計測した。 [tokenizerの固定版](000001-run-event-vlm-input-grid.md)

| 版 | 確認済み知識ID | M1・M2・M4の `D_m` | M3の `D_m` | 条件の保持 | 例外の保持 |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 35 | 1,000 × 35／19,536 = 1.792 | 1,000 × 35／19,860 = 1.762 | 39／66 | 5／6 |
| M | 40 | 1,000 × 40／24,025 = 1.665 | 1,000 × 40／24,371 = 1.641 | 48／66 | 5／6 |

分母の条件66件・例外6件を、採択前に審査を通過した知識項目の言語ごとに固定した。台帳に各条件・例外の本文ハッシュと審査時の出典locatorを記録し、採用行と合成文に保持した事実のIDを保存した。N/M manifest、shard、台帳から分子・分母を再計算した。出典内にある全条件・例外の網羅性は未計測で、未確認件数は `null`。#3149で出典を起点に標本検査する。

| 版 | 硬式 ／ ソフト行数 | 英語 ／ 日本語行数 | 硬式V4 subtype | ソフトV4 subtype |
| --- | --- | --- | --- | --- |
| N | 46 ／ 31 | 47 ／ 30 | 6／13 | 8／13 |
| M | 58 ／ 38 | 61 ／ 35 | 6／13 | 8／13 |

両版に上手サーブ、フォア・バックのグラウンドストロークとボレー、スマッシュの確認済み知識が両競技である。ソフトは下手サーブと正面ボレーもある。競技と言語は各2／2。subtypeの根拠、文書・章節・領域別の知識密度とtoken数、採択した文の出典はN/M manifestに保存した。今回の結果から学習時の混合比や既存の運用設定は変更していない。学習は後続課題が扱う。

| 指標 | 正式レビュー前 | 修正版 |
| --- | --- | --- |
| 知識層のID、M版の合成文 | 48 ID、120文 | 48 ID、115文 |
| N版の行数、Qwen本文token、独立原資料 | 79行、20,489、19群 | 77行、19,536、17群 |
| M版の行数、Qwen本文token、独立原資料 | 99行、25,260、19群 | 96行、24,025、17群 |
| Qwenの `D_m`（N、M） | 1.903、1.742 | 1.792、1.665 |
| 条件の保持（N、M） | 42／66、51／66 | 39／66、48／66 |
| 例外の保持（N、M） | 5／6、5／6 | 5／6、5／6 |
| 除外の判断（知識、自然文、合成） | 17、31、67 | 17、33、68 |

## 費用

| 実行種別 | Codex実行 | cache込み入力 | cache除外入力 | 出力 | 実行秒数の合計 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 試行の生成・審査 | 6 | 1,990,145 | 402,817 | 169,084 | 4,096.96 |
| 全バッチの生成・審査（試行を含む） | 14 | 5,336,266 | 936,138 | 360,803 | 9,314.25 |
| 旧報告に含まれた調整セッション | 5 | 86,900,536 | 1,542,328 | 515,652 | 3,425.69 |
| その後に既存版から回収した調整セッション | 1 | 28,028,098 | 406,594 | 139,727 | 106.82 |
| 正式レビュー修正の読み取り確認 | 1 | 28,730 | 17,594 | 225 | 12.67 |

旧報告の19実行（cache込み入力92,236,802・出力876,455 token、上限超過）は、上表の全バッチ14件と旧調整5件に対応する。共通ランナーのレシートからそれぞれを集計した。予算判定は並列起動前に各件の見込みを確保し、波終了後に実測の累計で再判定する。`curation_jobs` は生成・審査分を管理し、調整セッションは別の記録に残る。全バッチの48知識ID当たりはcache込み入力111,172.21、cache除外入力19,502.88、出力7,516.73 token。金額と個別クレジット消費は未観測。

## 版と再現

| manifest | SHA-256 |
| --- | --- |
| `clean-manifest.json` | `98854be1e35b26bb2e895b1943d1aac96f6f9f360acc14e5e10f120db652b69a` |
| `knowledge-manifest.json` | `2f5935850771697717ebedc13f1792705d2a0c913f40303d0c7baa4d20cb1d93` |
| `training-manifest.json` | `e6e369ce636f2b809e55d67cefd0e9e4d28a871b1b58079fd14da0d36c789d73` |
| `n-manifest.json` | `cbc2c139c043eb978259dfcbb12059b5853dbfd0f9b991669bccfbdb0013159b` |
| `m-manifest.json` | `c3e337b0815ab6d47c16c5c3b8e226358f080ced0b39ce89728bf60a719369f1` |

可視manifestは `data/tennis_domain_corpus/curated-3146-v2-r1/` に保存し、全層で入力選定・収集manifestのSHA-256を固定した。本文・独立検査・再照合・除外・保持台帳は `.private/curated-3146-v2-r1/` に保存した。N・MのJSONLのSHA-256はそれぞれ `b24eb9825749be372fdcfc2404c312b78a6dfe63689dc6324a1e4dd6bcd9ef32`、`1e64cc1c421367cc01db9a846d223c3bfa08a9869ad9fbcf81fbabd267ed0524`。除外一覧は `24780f7cbb6e895c59abe68b8c72ddb2bc6f067d2fca4242fb4c46e5b8533452`、保持台帳は `a887017b5ef3db45ba293229f4945e2628d834f05d4ad25e56b12fae3fe94e14`。利用は全親出典の条件に従う非公開の内部学習に限る。

再現には既存の収集版、clean版、候補・検査記録、#3134で固定した4 tokenizerのcacheを用いる。使用した依存は `pypdf 7.2.0`、`pyarrow 26.0.1`、`tokenizers 0.23.1`。releaseを再実行して5 manifestのSHA-256が一致した。JSONLを読み戻し、承認状態・全親出典・章節範囲・4 tokenizer本文token・同じ原資料群とM2 80対20を照合した。独立二重監査は #3149、最終入力固定とpacking検査は #3151 が扱う。 [再現手順](../../../src/tasks/event_vlm/domain_corpus/README.md#出典付き教材とn版m版)
