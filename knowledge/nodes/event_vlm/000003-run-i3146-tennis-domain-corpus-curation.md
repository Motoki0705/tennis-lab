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
  curation_version: curated-3146-v2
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
  synthesis_released_sentences: 120
  n_natural_rows: 79
  n_qwen_body_tokens: 20489
  n_independent_originals: 19
  n_knowledge_ids: 39
  n_qwen_knowledge_density: 1.90346
  m_natural_rows: 75
  m_synthetic_rows: 24
  m_natural_qwen_body_tokens: 20208
  m_synthetic_qwen_body_tokens: 5052
  m_synthetic_source_originals: 16
  m_independent_originals: 19
  m_knowledge_ids: 44
  m_qwen_knowledge_density: 1.74188
  curation_codex_invocations: 14
  curation_input_tokens: 5336266
  curation_cached_input_tokens: 4400128
  curation_uncached_input_tokens: 936138
  curation_output_tokens: 360803
  curation_worker_seconds: 9314.251
artifacts:
  run_dir: knowledge/runs/run-i3146-tennis-domain-corpus-curation
repro:
  commit: 7015453c68a5751bfca0976baa33147bb0c95e4e
  command: >-
    .venv/bin/python -m scripts.analysis.curate_domain_corpus release
    --plan knowledge/runs/run-i3146-tennis-domain-corpus-curation/plan.json
    --hub-cache "$TENNIS_VLM_HUB_CACHE"
parents:
- run-i3145-tennis-domain-corpus-collection
- run-event-vlm-input-grid
---

## 整備結果

訂正した収集版を使ってclean・knowledge・training層を生成した。原文・抽出JSON・台帳をハッシュで照合し、HTML・PDFの標準抽出を再実行した。既存OCRは収集時の記録と照合した。定型行19件を除いた124章節を原資料26群に結び、train 22群・dev 2群・test 2群に固定してからtrainの章節を整備した。選定章節では完全一致・近似重複の候補が0対だった。校正は英日それぞれの複製・規則番号違い・版違い・否定違いで行った。複製2対を完全一致として代表化し、規則番号・版・否定が異なる6対は候補として検出して両方を保持した。 [収集版 #3145](000002-run-i3145-tennis-domain-corpus-collection.md) · [整備計画](../../runs/run-i3146-tennis-domain-corpus-curation/plan.json)

明治4カメラのval/test 22クリップと2,472資産ハッシュ、GT 44ファイルを照合した。GTから抽出した666件の説明・根拠と候補本文を照合した結果、cleanとtrain候補107件で一致は0件だった。#3142の教師生成はtrain限定で、照合対象に追加できるval/test教師ファイルは0件だった。分割と重複検査は [コーパス設計](../../../src/tasks/event_vlm/domain_corpus/DESIGN.md) に従った。

## 出典と独立検査

初回の規則・打法・用具の試行では22知識IDと、教材101文中45文を採用可と判定した。出典範囲を改めて照合した結果、22 ID・45文を訂正版でも使えた。削除されたTennis Canadaの節を参照していた知識候補2件・教材候補5文は試行時点で不採用だった。訂正版の再照合ログに章節と理由を記録した。残り4バッチでは、研究対象・方法と判別できる範囲を各文に含めるよう指示した。Jalaliらの文献は接触前の硬式フォアハンド方向予測を扱い、V4の `unknown` の根拠から外した。本文内の独立した知識は、競技・適用範囲と主張を照合して数えた。共通の用語、同じ原典の別形式、再説明を理由に独立原資料数を増やしていない。

7バッチで生成と検査を別セッションにし、候補190文中125文が出典・競技差・判別条件の検査を通過した。候補190文には出典欄があり、出典欄が空の候補を拒否する経路は回帰テストで確認した。学習用のM版は120文を採用した。LSUの2025年学内大会の知識4件は適用範囲付きで知識層に保存した。採用候補だったLSUの自然文2件は章節抜粋内に大会と年の両方がなく、同群の合成2件・5文も最終shardから外れた。除外一覧には知識17件、自然文31件、教材67件の判断を記録した。教材67件は候補文65件と最終除外の教材2件を含む。

訂正後の収集判定は34セル中21セル充足、5セルは版未確定、8セルは不足だった。ソフトの `service_let`、`net_in`、`net_fault`、`bounce`、試合進行は版未確定の状態を保存した。硬式の下手サーブ、正面ボレー、サービスレット、ラリーのネットイン・ネットフォルト、判別不能、試合進行と、ソフトの判別不能は不足を維持した。一般規則の採用条件を満たさなかったため、最終shardで規則領域の行は0件だった。 [訂正版の根拠](000002-run-i3145-tennis-domain-corpus-collection.md)

## CPT本文の実測

| 版・種別 | 行数 | 独立原資料 | M1本文token | M2本文token | M3本文token | M4本文token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N 自然文 | 79 | 19 | 20,489 | 20,489 | 20,823 | 20,489 |
| N 合成 | 0 | 0 | 0 | 0 | 0 | 0 |
| M 自然文 | 75 | 19 | 20,208 | 20,208 | 20,513 | 20,208 |
| M 合成 | 24 | 16 | 5,052 | 5,052 | 5,082 | 5,052 |
| M 全体 | 99 | 19 | 25,260 | 25,260 | 25,595 | 25,260 |

両版の原資料19群は同一。M版には自然文75章節と教材24件（章節8・FAQ 6・比較表6・ケーススタディ4）がある。合成教材の16原資料群は自然文19群に含まれる。合成比率はM1・M2・M4が5,052／25,260で20.000%、M3が5,082／25,595で19.855%。特殊tokenを加えず本文を計測し、固定revisionの値をJSONLから再計算した。 [tokenizerの固定版](000001-run-event-vlm-input-grid.md)

| 版 | 確認済み知識ID | M1・M2・M4の `D_m` | M3の `D_m` | 条件の保持 | 例外の保持 |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 39 | 1,000 × 39／20,489 = 1.903 | 1,000 × 39／20,823 = 1.873 | 42／66 | 5／6 |
| M | 44 | 1,000 × 44／25,260 = 1.742 | 1,000 × 44／25,595 = 1.719 | 51／66 | 5／6 |

Mは知識IDが5件増え、確認済み条件の保持も増えた。本文tokenの増加が大きく、M2の知識密度は下がった。条件・例外の分母は、本文採択前に審査を通過した知識項目の言語別の条件・例外で、題材全体の全条件を尽くした数ではない。

| 版 | 硬式 ／ ソフト行数 | 英語 ／ 日本語行数 | 硬式V4 subtype | ソフトV4 subtype |
| --- | --- | --- | --- | --- |
| N | 48 ／ 31 | 48 ／ 31 | 6／13 | 8／13 |
| M | 61 ／ 38 | 63 ／ 36 | 6／13 | 8／13 |

両版に上手サーブ、フォア・バックのグラウンドストロークとボレー、スマッシュの確認済み知識が両競技である。ソフトは下手サーブと正面ボレーもある。競技と言語は各2／2。subtypeの根拠、文書・章節・領域別の知識密度とtoken数、採択した文の出典はN/M manifestに保存した。今回の結果から学習時の混合比や既存の運用設定は変更していない。学習は後続課題が扱う。

## 費用

| 範囲 | Codex実行 | cache込み入力 | cache除外入力 | 出力 | 実行秒数の合計 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 試行 | 6 | 1,990,145 | 402,817 | 169,084 | 4,096.96 |
| 全バッチ | 14 | 5,336,266 | 936,138 | 360,803 | 9,314.25 |
| 残りバッチ完了時に回収済みの調整ターンを含む | 17 | 42,808,033 | 1,729,889 | 613,738 | 11,925.09 |
| 成果生成までに完了した調整ターンを含む | 18 | 65,712,835 | 2,081,987 | 740,473 | 12,487.36 |

全バッチの48知識ID当たりはcache込み入力111,172.21、cache除外入力19,502.88、出力7,516.73 token。金額と個別クレジット消費は未観測。旧収集版の残りジョブは資源待ちで停止し、Codex起動は0回だった。各回の利用量は共通ランナーの記録から集計した。 cache込み入力6,000万tokenに達したのは、教材生成・独立検査がすべて終了した後、成果確定の調整ターンを加算した時点だった。以後はコマンド入口の修正と検証を行った。

## 版と再現

| manifest | SHA-256 |
| --- | --- |
| `clean-manifest.json` | `fd2447d7b2b9f6eeada7ff34d97eda3b85b0ab84214ed8206807b4ac9e49fdd7` |
| `knowledge-manifest.json` | `33deeb800613212c28d03c58620cd4768645973bcc3afa642f5cfc3485267f09` |
| `training-manifest.json` | `63ab4322fb7631c93a21a759bb9d91ec2c4dcc23f224fb3621b43a82e0c1543d` |
| `n-manifest.json` | `9ccfefc473da59f8dd1be8079bd0c4b7368a67962890695aee41fa2aa17f499a` |
| `m-manifest.json` | `9378cd351ae71a2db872ead39c15596588f8d807df1cf68acc6970e4f2b2d9f8` |

可視manifestは `data/tennis_domain_corpus/curated-3146-v2/` に保存した。入力選定・収集manifestのSHA-256を全層に記録した。所有者専用の同版に本文・独立検査・再照合ログ・除外一覧を保存した。N・MのJSONL SHA-256はそれぞれ `1568418fc4bd6646127ef75347519acd31e2cfb37617080b406bcc9dfbc0110b`、`054e926e016dce1f62971f0710174b1a60753906eb68aadd27912f272e77ea17`。除外一覧のSHA-256は `160d1f6116e46da599aa56bc0bfb9ad4a94bbd5763a9d13979498c76c9e48c4c`。利用は全親出典の条件に従う非公開の内部学習に限る。

再現には既存の収集版、clean版、候補・検査記録、#3134で固定した4 tokenizerのcacheを用いる。使用した依存は `pypdf 7.2.0`、`pyarrow 26.0.1`、`tokenizers 0.23.1`。releaseを再実行して5 manifestのSHA-256が一致した。JSONLを読み戻し、承認状態・全親出典・章節範囲・4 tokenizer本文token・同じ原資料群とM2 80対20を照合した。独立二重監査は #3149、最終入力固定とpacking検査は #3151 が扱う。 [再現手順](../../../src/tasks/event_vlm/domain_corpus/README.md#出典付き教材とn版m版)
