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
  pilot_version: pilot-3145-v2
  expansion_version: expanded-3145-v2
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
  selected_sections: 124
  selected_tokens: 71817
  required_cell_source_floors_met: 21
  required_cells_edition_unconfirmed: 5
  required_cells_insufficient: 8
  held_or_excluded_in_raw_clean_or_selection: 0
  training_files: 0
  discovery_codex_invocations: 10
  discovery_input_tokens: 22677720
  discovery_cached_input_tokens: 21205248
  discovery_uncached_input_tokens: 1472472
  discovery_output_tokens: 218314
  discovery_worker_elapsed_seconds: 5984.67
repro:
  commit: 45aaa113028ee6bb112779ef623cb6203ab5c276
  command: >-
    .venv/bin/python -m scripts.analysis.audit_domain_corpus_pilot expanded-3145-v2
    --stage expansion --selection data/tennis_domain_corpus/expanded-3145-v2/collection-selection.json
    --tokenizer "$QWEN35_TOKENIZER" --output /tmp/tennis-corpus-3145-audit.json
---

## 考察 / Findings

#3145の収集結果を、正式レビューの訂正を反映した `pilot-3145-v2` と `expanded-3145-v2` に固定した。初回拡張では34セル中21件の出典条件を満たした。pilotからの増分は硬式の上手サーブ、ストローク、フォア・バックのボレー、スマッシュとソフトの正面・フォアボレーが中心だった。知識項目の整備と品質監査は #3146・#3149 が扱う。 [設計正本](../../../src/tasks/event_vlm/domain_corpus/DESIGN.md) · [#3145](https://github.com/Motoki0705/tennis-lab/issues/3145)

| 収集版 | 台帳 | 取得件数／独立原典 | 選定独立出典 | 選定章節 | Qwen3.5-4B token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot | 52 | 14／12 | 11 | 72 | 32,504 |
| 初回拡張 | 119 | 32／28 | 26 | 124 | 71,817 |

ソフトは日本語6出典・13,321 token、英語2出典・8,503 token。硬式は日本語5出典・6,454 token、英語13出典・43,539 token。pilotから選定本文は15独立出典、52章節、39,313 token増えた。特殊tokenを付けず章節ごとに計測した。

### 領域・言語・資料種別

各組は独立出典数／選定token数。同じ区画が複数領域を支える場合は各領域に計上する。組合せの記載がない資料種別は0件。

| 領域 | 日本語 | 英語 |
| --- | --- | --- |
| 規則・審判 | 公式解説 2／3,690 | 公式解説 1／741、大会公式規則 1／1,124 |
| 打法・技術指導 | 指導資料 4／8,310、研究 2／5,509 | 公式解説 1／356、研究 7／22,410 |
| 動作・バイオメカニクス | 指導資料 3／4,131、研究 1／2,434 | 研究 7／21,025 |
| ボールと接触の物理 | 0 | 研究 1／4,711 |
| 判別知識・境界 | 指導資料 3／4,027、公式解説 3／2,644、研究 1／3,075 | 公式解説 1／292、大会公式規則 1／667、研究 6／18,853 |
| 戦術・試合文脈 | 指導資料 2／3,050、公式解説 1／773 | 研究 5／18,214 |
| 用語・対訳 | 指導資料 4／2,984、公式解説 2／904 | 公式解説 1／356、研究 3／7,192 |
| 用具・コート | 公式解説 3／747 | 公式解説 1／98、研究 1／2,895 |

### 必須セルの収集判定

件数は独立した該当出典／設計上の最低数。充足は表の出典数と収集時に確認した規則資料の適用範囲を指す。個別の定義・観測・対比・例外と学習用の必須ゲートは #3146・#3149 で確認する。

集計順は充足／版未確定／不足。pilotは **10／5／19 → 9／5／20**。LSUを学内大会に限ったため、硬式 `service_let` の一般セルは0／1で不足になった。初回拡張は **23／5／6 → 21／5／8**。硬式 `service_let` と `unknown` を不足に訂正した。JSTAの規則5セルは両版とも版未確定とした。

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
| `service_let` | 0／1 版未確定 | 0／1 不足。接触物ごとの扱いと方式別の例外が揃う一般公式根拠がない |
| `net_in` | 0／2 版未確定 | 1／2 不足。一般のラリーで独立照合が1件不足 |
| `net_fault` | 0／2 版未確定 | 1／2 不足。一般のラリーで独立照合が1件不足 |
| `bounce` | 0／2 版未確定 | 2／2 充足。通常のバウンドとラインの根拠。確認済みレットの初回着地はV4契約で扱う |
| `unknown` | 0／1 不足。球・ラケットが見えない条件の根拠不足 | 0／1 不足。接触やイベント大分類が判別不能となる条件の検証資料がない |
| `rules_progress` | 0／2 版未確定 | 1／2 不足。ダブルスのサービス順・ポイント外の返送を裏づける一般資料が不足 |
| `terminology` | 4／2 充足 | 4／2 充足 |
| `equipment_court` | 3／2 充足 | 2／2 充足 |
| `tactics_context` | 4／2 充足 | 4／2 充足 |

Tennis Canadaの得点・規則解説は、ネットで止まったラリー球と有効な着地、バウンドと得点を支える。打ち方の解説は通常のサービスレットの着地・打ち直しの範囲に限られ、帯・ストラップ、ポストとの違い、方式別の例外を揃える公式根拠は不足した。高砂市テニス協会の2021年解説はポスト・シングルススティック接触の補助例で、LSUは2025年学内大会に限った。World Tennis掲載ITF規則・LTA・USTA・Tennis Australiaは個人・非商用利用限定等で除外を維持し、School Sport SAの経路はrobots 403で保留した。 [Tennis Canadaの打ち方](https://www.tenniscanada.com/play/tennis-101/tennis-shot-playbook) · [Tennis Canadaの得点と規則](https://www.tenniscanada.com/play/tennis-101/tennis-points-rules) · [高砂市テニス協会の事例](https://takasagocity.com/%E3%82%B5%E3%83%BC%E3%83%96%E3%81%AE%E3%83%9C%E3%83%BC%E3%83%AB%E3%81%AB%E5%BD%93%E3%81%9F%E3%81%A3%E3%81%9F%E3%82%89/) · [LSU学内大会規則](https://www.lsu.edu/urec/programs/intramural-sports/im-rules/tennis-rules-2025.pdf)

打ち方の解説はサービスゲームを終えた時点で交代すると読める。同団体の得点・規則解説 `section:25` はセットの奇数ゲーム後に交代と定めており、この食い違いを含む `tennis-canada-shot-playbook` の `section:10#panel-how-a-service-game-works-b27874-l2-title` 全体を選定から外した。通常例の確認範囲は選定メモに記録した。 [Tennis Canadaの打ち方](https://www.tenniscanada.com/play/tennis-101/tennis-shot-playbook) · [Tennis Canadaの得点と規則](https://www.tenniscanada.com/play/tennis-101/tennis-points-rules)

ソフトのJSTA公式解説は連盟自身の指導手引きに2016年の配布経路があり、2026年の審判ページには現行版の案内と別に再掲されている。両方を照合しても解説が従う規則版は確定できなかった。現行規則は販売資料、ISTFの公開経路はrobots拒否だった。ソフトの正面・フォアボレーは栃木県連指導書をOCRで確認した。ソフトの時間・視点に関する候補は、接触が確認できない条件の裏づけと収集条件の両方が揃わなかった。 [JSTA公式案内](https://jsta.or.jp/judge_tech/) · [JSTA指導手引き](https://jsta.or.jp/wp-content/uploads/2026/04/bukatu_shidou_c.pdf) · [栃木県連](https://www.soft-tennis.com/tochigi/)

Jalaliらは硬式フォアハンドの映像をラケットと球の接触時点まで提示し、接触前に時間マスクを入れて左右の打球方向の予測を比較した。選定した既存5章節は方向予測の補助資料として扱う。接触の有無やイベント大分類の判別不能条件はこの実験の評価対象に含まれず、`unknown` の根拠から外した。 [実験論文](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2019.01969/full)

### 探索費用と停止理由

共通ランナーで日英10担当を実行し、すべての探索結果に使用量の終了記録があった。並列は初回7担当、追加3担当。実行時間は各runを足した5,984.67秒。親が設定した上限はpilotの探索6実行の4倍で、調整ターンの記録は別ファイルに残した。

| 測定値 | 探索実測 | 上限消費率 | 選定本文1 token当たり | 拡張増分1 token当たり |
| --- | ---: | ---: | ---: | ---: |
| 入力（cache込み） | 22,677,720 | 72.06% | 315.77 | 576.85 |
| 入力（cache部分） | 21,205,248 | — | 295.27 | 539.40 |
| 入力（cache除外） | 1,472,472 | 52.61% | 20.50 | 37.46 |
| 出力token | 218,314 | 56.19% | 3.04 | 5.55 |
| 実行秒数 | 5,984.67 | — | 0.0833 | 0.1522 |

請求額とクレジットの個別消費は観測できず、金額／選定tokenは算出していない。検証済み知識ID当たりの計算に必要な使用量は版内の `cost-collection.json` に保存した。知識IDの分母は #3146 の整備で確定する。

探索は独立出典28／96、当時の選定本文72,057／400,000 tokenで止めた。レビュー修正では取得済み本文の照合を行い、1章節・240 tokenを選定から外した。探索実測は当時の終了記録を使い、選定token当たりの値を訂正後の母数で計算した。全34セルの理由は各v2版の `collection-coverage-review.json` に記録した。

### 原文の照合と引継ぎ

初回拡張の台帳119件の内訳は取得32、保留60、除外27。v1を起点にpilotの原文14件・抽出文書12件、初回拡張の原文32件・抽出文書29件をバイト単位で照合してv2へ継承した。取得記録は両版で一致し、source ID・章節locatorを引き継いだ。選定した124章節に完全一致・近似重複の候補は0対。保留・除外からraw・clean・選定へ混入した資料、知識ファイル、学習ファイルは各0件。

Pilotの保留25件を再確認し、栃木県連1件を取得、LTAの1件を個人利用限定により除外、23件を保留とした。MDPIの2件は同じrobots.txtのパス形式異常で保留を維持した。先頭が `/` でない2つのパス指定を確認し、取得器はアクセス判定不能として本文の要求を止めた。 [LTAサイト規約](https://www.lta.org.uk/about-us/governance-and-structure/policies/website-terms-conditions) · [RFC 9309 §2.2](https://www.rfc-editor.org/rfc/rfc9309.html#section-2.2)

各v2版の `collection-manifest.json` に未選定文書を含む全cleanファイルのSHA-256を固定した。監査は選定節のtoken数を保った本文変更と未選定文書の破損を拒否した。原文と抽出本文は同版の所有者専用ローカル領域に保管した。再計測には固定revisionの `tokenizer.json` のパスを `QWEN35_TOKENIZER` で渡す。

| 版ディレクトリ | Manifest SHA-256 |
| --- | --- |
| `data/tennis_domain_corpus/pilot-3145-v2/` | `621848b359249e34e2fdf2fbae0ff5c5fafc65110be7c63062064ba0eee1f54d` |
| `data/tennis_domain_corpus/expanded-3145-v2/` | `9329fc8fb3e8e620725bd8bd1888800dec9619fb403d9a98432aae4ad21a8718` |

#3146の新しい入力は `expanded-3145-v2`。選定SHA-256は `40126d482f3137d4096cc344f8f91a07adcec2224e175cbd583a93ecb681defe`。変更した出典・locators・適用範囲は同版の `collection-review-delta.json` に記録した。上記のTennis Canada節は採用対象から外れ、Jalaliらの章節は方向予測の場面に限る。高砂市協会の `section:1` はポスト等の参考例、レッツの `#page=7` はバウンドの補助資料に分類した。 [#3146](https://github.com/Motoki0705/tennis-lab/issues/3146)
