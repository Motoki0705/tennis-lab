# #3145 テニス資料を分野別に収集しsource registryを整える（pilot段階）

担当issue #3145 の本文が作業範囲と受入条件の正本。

## 入力

- 設計正本 `src/tasks/event_vlm/domain_corpus/DESIGN.md` と収集・整備基盤（#3143、PR #3189 でmainにマージ済み）。taxonomy・必須セル・source policy・層構成・規模と費用・費用記録の手順はこの正本に従う。食い違いを見つけたら、実装を変えずに根拠を付けて `needs_parent` で返す。
- 資料の所在と利用条件の調査: `knowledge/reports/tennis-vlm-cpt/axis-d-source-survey.md`（候補・保留・除外の実例）。
- 人間の判断:
  - 2026-12-01: 明示ライセンスの資料に加え、ログイン・有料契約なしで公開され、robots.txtと利用規約で収集が禁止されていない資料を、著作権法30条の4で非公開の内部学習に使う。原文は非公開のローカル領域だけに置き、再配布しない。アクセス制御・ペイウォールは回避しない。
  - 2026-12-02: 利用規約が利用を個人・私的・非商用に限る資料は、手動の1件取得を含めて除外する。ITF『Rules of Tennis』（World Tennis公開PDF）は除外。硬式の規則セルは、条件を満たす代替資料（明示ライセンスの二次資料、他団体の公開解説など）を探し、見つからなければ要件を緩めず「不足」として件数と理由を報告する。#3145 のコメント https://github.com/Motoki0705/tennis-lab/issues/3145#issuecomment-7328602764
  - 2026-12-02: 人間は以後の確認を親に任せた。拡張の可否などは親が決める。

## 今回のターンで行うこと（pilot）

1. DESIGN.md の pilot 上限（独立出典24件、章節160件、Qwen3.5-4Bの採用本文10万token）までを収集する。ソフトテニスを優先し、硬式も含める。日本語・英語。
2. 収集は、知識領域（規則・審判、打法の定義・技術指導、動作・バイオメカニクス、ボールと接触の物理、判別知識・境界事例、戦術・試合文脈、用語・対訳）× 言語で分担し、Codex（`.agents/ops/lib/agents.conf` の `CODEX_MODEL`）を `codex exec` で並列に使ってよい。並列数は8までにする（別のcampaignがCodexを30並列で使用中のため、429が多ければ下げる）。候補探索 → 利用条件の確認（不明・個人利用限定は隔離・除外） → 基盤の取得器で取得 → registry記録の順にし、本文の取得は必ず基盤の取得器を通す（robots・待機・source ID単位の重複防止を迂回しない）。
3. 失敗・保留・除外の理由をregistryに残す。DESIGN.mdの費用記録の手順で、Codex実行の回数・token（cache込み・除く）・時間を全件記録し、知識ID当たり・採用token当たりの費用を集計する。
4. 領域 × 言語 × 資料種別の独立資料数・token数・必須セルの充足を集計する。硬式の規則セルの充足状況と代替資料の有無を明記する。
5. 長時間になる場合は本体を `tl parent-local-jobs start` で起動し、job IDを `wait.kind: "local"` で宣言して終了してよい。結果を受け取ったターンで集計する。
6. 集計・費用・registryの検証スクリプトの結果をまとめ、検証コードがあればcommit・pushしてdraft PRにする（原文・本文はgit管理しない）。`needs_parent` で返し、拡張（DESIGN.mdの初回拡張: 独立出典96件・採用本文40万token、費用上限はpilot実測の4倍目安）に進むべきかの推奨と、不足領域の再割当て案を書く。

親の決定を受けた次のターンで拡張を行い、knowledge記録とready PRを作る。
## 共通のモジュール配置（親 #2750 の子タスク間の取り決め）

- 新設モジュールは `src/tasks/event_vlm/`。上位の `src/tasks/event_vlm/README.md` と、AGENTS.md のモジュール表への追記は、短窓・契約の子タスク #3135 が担当する。
- 他の子タスクは自分のサブパッケージ（例: `vlm_inputs/`、`web_events/`、`teacher/`、`domain_corpus/`）にREADMEを置く。上位READMEが先にmainに入っていれば、その表へ1行を追加する。まだ無い場合は、空の `src/tasks/event_vlm/__init__.py` だけを作り、上位READMEは作らない。
- 大容量の生成物は `data/event_vlm/<version>`（SFT）と `data/tennis_domain_corpus/<version>`（DAPT）に置く。campaignの作業出力は `outputs/event_vlm/...` に置く。いずれもgit管理しない。
- Codexを内部で並列起動するcampaignでは、`.agents/ops/lib/agents.conf` の `CODEX_MODEL` を使う。worker終了後も続く長時間の本体は `tl parent-local-jobs start` で起動し、job IDを `waiting: local` で宣言する。
- 費用について: 人間の合意により、Codexの週次利用枠を超えてもクレジットで継続してよい。ただし大規模投入の前にpilotで費用と品質を実測し、親へ報告して確認を受ける。
