---
id: run-i3145-tennis-domain-corpus-collection
type: run
task: event_vlm
sequence: 2
recorded_at: '2026-12-02'
title: テニス知識コーパスの資料収集pilotと初回拡張
issue: 3145
provider: codex
date: '2026-12-02'
status: done
summary_impact: none
config:
  pilot_version: pilot-3145-v1
  expansion_version: expanded-3145-v1
  tokenizer: Qwen/Qwen3.5-4B
  tokenizer_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  tokenizer_sha256: 5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42
  expansion_max_independent_sources: 96
  expansion_max_selected_tokens: 400000
metrics:
  registry_entries: 119
  acquired_entries: 32
  acquired_independent_sources: 28
  selected_independent_sources: 26
  selected_sections: 125
  selected_tokens: 72057
  required_cell_source_floors_met: 23
  required_cells_edition_unconfirmed: 5
  required_cells_insufficient: 6
  held_or_excluded_in_raw_clean_or_selection: 0
  training_files: 0
  discovery_codex_invocations: 10
  discovery_input_tokens: 22677720
  discovery_cached_input_tokens: 21205248
  discovery_uncached_input_tokens: 1472472
  discovery_output_tokens: 218314
  discovery_worker_elapsed_seconds: 5984.67
repro:
  commit: 8ef7e47d88ba3eea0f2519af5b27974c50587315
  command: >-
    .venv/bin/python -m scripts.analysis.audit_domain_corpus_pilot expanded-3145-v1
    --stage expansion --selection data/tennis_domain_corpus/expanded-3145-v1/collection-selection.json
    --tokenizer "$QWEN35_TOKENIZER" --output /tmp/tennis-corpus-3145-audit.json
---

## 考察 / Findings

#3145の収集結果を `expanded-3145-v1` に固定した。出典の最低数と規則資料の適用範囲を確認できたセルは34件中23件。増分は硬式の上手サーブ、ストローク、フォア・バックのボレー、スマッシュとソフトの正面・フォアボレーが中心だった。知識項目の整備と品質監査は #3146・#3149 の段階にあり、現時点の採用方針や学習構成はこの収集で決定していない。 [設計正本](../../../src/tasks/event_vlm/domain_corpus/DESIGN.md) · [#3145](https://github.com/Motoki0705/tennis-lab/issues/3145)

| 収集版 | 台帳 | 取得件数／独立原典 | 選定独立出典 | 選定章節 | Qwen3.5-4B token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot | 52 | 14／12 | 11 | 72 | 32,504 |
| 初回拡張 | 119 | 32／28 | 26 | 125 | 72,057 |

ソフトは日本語6出典・13,321 token、英語2出典・8,503 token。硬式は日本語5出典・6,454 token、英語13出典・43,779 token。初回拡張で選定した本文は15独立出典、53章節、39,553 token増えた。特殊tokenを付けず章節ごとに計測した。

### 領域・言語・資料種別

各組は独立出典数／選定token数。同じ区画が複数領域を支える場合は各領域に計上する。組合せの記載がない資料種別は0件。

| 領域 | 日本語 | 英語 |
| --- | --- | --- |
| 規則・審判 | 公式解説 2／3,690 | 公式解説 1／981、大会公式規則 1／1,124 |
| 打法・技術指導 | 指導資料 4／8,310、研究 2／5,509 | 公式解説 1／596、研究 7／22,410 |
| 動作・バイオメカニクス | 指導資料 3／4,131、研究 1／2,434 | 研究 7／21,025 |
| ボールと接触の物理 | 0 | 研究 1／4,711 |
| 判別知識・境界 | 指導資料 3／4,027、公式解説 3／2,644、研究 1／3,075 | 公式解説 1／532、大会公式規則 1／667、研究 6／18,853 |
| 戦術・試合文脈 | 指導資料 2／3,050、公式解説 1／773 | 研究 5／18,214 |
| 用語・対訳 | 指導資料 4／2,984、公式解説 2／904 | 公式解説 1／356、研究 3／7,192 |
| 用具・コート | 公式解説 3／747 | 公式解説 1／98、研究 1／2,895 |

### 必須セルの収集判定

件数は独立した該当出典／設計上の最低数。充足は表の出典数と収集時に確認した規則資料の適用範囲を指す。個別の定義・観測・対比・例外と学習用の必須ゲートは #3146・#3149 で確認する。

| セル | ソフトテニス | 硬式テニス |
| --- | --- | --- |
| `serve_overhead` | 2／2 充足 | 2／2 充足 |
| `serve_underhand` | 2／1 充足 | 0／1 不足。硬式の低い打点とリリース順を明記する資料なし |
| `groundstroke_forehand` | 2／2 充足 | 4／2 充足 |
| `groundstroke_backhand` | 2／2 充足 | 4／2 充足 |
| `volley_forehand` | 2／2 充足 | 3／2 充足 |
| `volley_backhand` | 2／2 充足 | 3／2 充足 |
| `volley_center` | 1／1 充足 | 0／1 不足。正面の短いブロックと側を選ぶ例を区別できる利用可能な資料なし |
| `smash` | 2／2 充足 | 2／2 充足 |
| `service_let` | 0／1 版未確定 | 2／1 充足。一般向け通常方式の範囲 |
| `net_in` | 0／2 版未確定 | 1／2 不足。一般のラリーで独立照合が1件不足 |
| `net_fault` | 0／2 版未確定 | 1／2 不足。一般のラリーで独立照合が1件不足 |
| `bounce` | 0／2 版未確定 | 2／2 充足。通常のバウンド・ライン・レット着地の根拠 |
| `unknown` | 0／1 不足。球・ラケットが見えない条件の根拠不足 | 1／1 充足。接触前後の時間遮蔽実験の範囲 |
| `rules_progress` | 0／2 版未確定 | 1／2 不足。ダブルスのサービス順・ポイント外の返送を裏づける一般資料が不足 |
| `terminology` | 4／2 充足 | 4／2 充足 |
| `equipment_court` | 3／2 充足 | 2／2 充足 |
| `tactics_context` | 4／2 充足 | 4／2 充足 |

Tennis CanadaのTennis 101は一般硬式向けの公式解説1原典として採用した。通常のサービスレット、ネットで止まった場合と有効な着地、ラリー中のバウンドと得点を支える。高砂市テニス協会の2021年解説でサービス球のポスト・シングルススティック接触の区別を補った。帯・ストラップの例外と現行ITF版での適用は確認が残る。LSUの資料は2025年学内大会に限った。World Tennis掲載ITF規則・LTA・USTA・Tennis Australiaは個人・非商用利用限定等で除外を維持し、School Sport SAの経路はrobots 403で保留した。 [Tennis Canadaの打ち方](https://www.tenniscanada.com/play/tennis-101/tennis-shot-playbook) · [Tennis Canadaの得点と規則](https://www.tenniscanada.com/play/tennis-101/tennis-points-rules) · [高砂市テニス協会の事例](https://takasagocity.com/%E3%82%B5%E3%83%BC%E3%83%96%E3%81%AE%E3%83%9C%E3%83%BC%E3%83%AB%E3%81%AB%E5%BD%93%E3%81%9F%E3%81%A3%E3%81%9F%E3%82%89/) · [LSU学内大会規則](https://www.lsu.edu/urec/programs/intramural-sports/im-rules/tennis-rules-2025.pdf)

ソフトのJSTA公式解説は連盟自身の指導手引きに2016年の配布経路があり、2026年の審判ページには現行版の案内と別に再掲されている。両方を照合しても解説が従う規則版は確定できなかった。現行規則は販売資料、ISTFの公開経路はrobots拒否だった。大会ごとの版指定や競技注意は、一般の5セルの充足へ繰り入れていない。ソフトの正面・フォアボレーは栃木県連指導書をOCRで確認した。ソフトの時間・視点に関する候補は、接触が確認できない条件の裏づけと収集条件の両方が揃わなかった。硬式のJalaliらの実験はショット方向の判別を扱い、全打法やあらゆる遮蔽には一般化しない。 [JSTA公式案内](https://jsta.or.jp/judge_tech/) · [JSTA指導手引き](https://jsta.or.jp/wp-content/uploads/2026/04/bukatu_shidou_c.pdf) · [栃木県連](https://www.soft-tennis.com/tochigi/) · [Jalaliらの実験](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2019.01969/full)

### 探索費用と停止理由

共通ランナーで日英10担当を実行し、すべての探索結果に使用量の終了記録があった。並列は初回7担当、追加3担当。実行時間は各runを足した5,984.67秒。親が設定した上限はpilotの探索6実行の4倍で、調整ターンの記録は別ファイルに残した。

| 測定値 | 探索実測 | 上限消費率 | 選定本文1 token当たり | 拡張増分1 token当たり |
| --- | ---: | ---: | ---: | ---: |
| 入力（cache込み） | 22,677,720 | 72.06% | 314.72 | 573.35 |
| 入力（cache部分） | 21,205,248 | — | 294.28 | 536.12 |
| 入力（cache除外） | 1,472,472 | 52.61% | 20.43 | 37.23 |
| 出力token | 218,314 | 56.19% | 3.03 | 5.52 |
| 実行秒数 | 5,984.67 | — | 0.0831 | 0.1513 |

請求額とクレジットの個別消費は観測できず、金額／選定tokenは算出していない。検証済み知識ID当たりの計算に必要な使用量は版内の `cost-collection.json` に保存した。知識IDの分母は #3146 の整備で確定する。

独立出典28／96、選定本文72,057／400,000 tokenで止めた。出典条件を満たしたセル、版が特定できないセル、追加探索で有効な資料が得られなかったセルの停止理由をすべて `collection-coverage-review.json` に記録した。残った不足では経路・規約・版、または対象条件を裏づける観測へ課題が集中した。

### 原文の照合と引継ぎ

台帳119件の内訳は取得32、保留60、除外27。取得済みのpilot原文14件は再取得せず、SHA-256と取得記録を照合して継承した。全32原文のSHA-256、29抽出文書の来歴と本文ハッシュを再検証した。選定した125章節に完全一致・近似重複の候補は0対。保留・除外からraw・clean・選定へ混入した資料、知識ファイル、学習ファイルは各0件。

Pilotの保留25件を再確認し、栃木県連1件を取得、LTAの1件を個人利用限定により除外、23件を保留とした。MDPIの2件は同じrobots.txtのパス形式異常で保留を維持した。先頭が `/` でない2つのパス指定を確認し、取得器はアクセス判定不能として本文の要求を止めた。 [LTAサイト規約](https://www.lta.org.uk/about-us/governance-and-structure/policies/website-terms-conditions) · [RFC 9309 §2.2](https://www.rfc-editor.org/rfc/rfc9309.html#section-2.2)

`data/tennis_domain_corpus/expanded-3145-v1/` に `registry/`、選定・集計・セル別の判断・費用・重複検査と `collection-manifest.json` を保存した。manifestのSHA-256は `765b8994e47b7df6e720749284fef8cdd5f06fcb840d619df3f4266625c0b263`。再計測は上のコマンドに、固定revisionの `tokenizer.json` のパスを `QWEN35_TOKENIZER` で渡す。原文と抽出本文は同版の所有者専用ローカル領域に保管した。
