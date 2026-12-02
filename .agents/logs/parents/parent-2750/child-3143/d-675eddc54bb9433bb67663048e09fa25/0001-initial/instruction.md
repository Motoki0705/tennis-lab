# #3143 知識コーパスの設計正本と収集・整備基盤を作る

担当issue #3143 の本文が作業範囲と受入条件の正本。

## 入力

- 親の設計判断（正本の入力）: https://github.com/Motoki0705/tennis-lab/issues/3138#issuecomment-7316424103 。`gh issue view 3138 --comments` で読める。採用・保留・不採用はこの記録に従う。変える必要があると判断したら、実装せずに根拠を付けて `needs_parent` で返す。
- 先行研究の4軸レビュー（#3138）: 記録PR #3172（mainにマージ済み）。`knowledge/reports/tennis-vlm-cpt/` に4軸の報告書と提案がある。特に軸Dの資料所在・利用条件の調査（source survey）は、source registryの初期候補とpolicy判定の実例になる。
- V4のラベル定義: `knowledge/runs/run-i2733-meiji-event-labels-v4/README.md`、`src/tennis_scene/ball_event_labels.py`。
- 人間合意（2026-12-01）の資料利用条件は #3143 本文に転記済み。

## 今回のターンで行うこと

1. 設計正本 `src/tasks/event_vlm/domain_corpus/DESIGN.md` の草案を作る。親の判断記録の内容を設計として具体化する（判断記録へのリンクを付ける。経緯の再掲はしない）。
   - taxonomy: 知識領域→下位トピック→知識項目の階層の初版。13 subtypeとの対応表。各項目の欄（競技・規則版、定義、観測証拠、時系列、対比、例外、判別不能条件、出典箇所）。
   - 必須セルの案: 「競技 × 13 subtype（＋規則・用語・用具などの領域）」のうち、収集で必ず埋めるセルと、適用不能のセルの一覧。各セルに必要な独立出典の最小数の案。
   - 層構成（source registry / raw / clean / knowledge / training）と各層のschema。
   - 品質rubric初版（必須ゲートと個別評点、判定の尺度）、知識密度の定義と計算手順。
   - split規約と重複除去の手順。
   - 規模・費用の予算案と、レビューループの終了基準の数値案（最小差、標本数、最大4ラウンド、停滞2ラウンド）。数値は案として示し、親が決める。
2. 基盤コードをテスト付きで実装する（#3143の「基盤コード」の項目すべて）。
   - 取得器はrobots.txtの判定結果とその取得日時・本文hashをregistryに残し、禁止・判定不能（403/429/503、形式不明）は取得せずに理由を記録して止まる。User-Agentは汎用のクライアント名とし、個人情報を入れない。ログインやペイウォールを回避する処理は書かない。
   - 判定が「保留」「除外」の資料をraw層へ保存できない構造にする（静かなフォールバックの禁止）。
   - 重複除去は、否定・数字・規則番号・版を消さない正規化と、日英別に校正できるMinHashのパラメータを持つ。
3. storage tierの `dataset_containers` に `data/tennis_domain_corpus` を登録する（`.agents/ops/storage_tier/config.toml`）。raw層はローカルの非公開保存に限る。
4. 小さなsmoke: 軸Dの調査で「候補」とされた資料から3〜5件だけを、実装した取得器で実際に取得し、registry → raw → clean → 重複検査 までを通す。取得した原文はgit管理しない。
5. ここまでをcommitし、push前に `needs_parent` で返す。報告には、DESIGN.mdの草案のうち親が決める必要がある項目（必須セル、出典数の最小値、予算、終了基準の数値）を一覧にし、それぞれの推奨値と根拠を書く。smokeで見つかった問題（抽出の欠損、robots判定の曖昧さなど）も書く。

親の決定を受けた次のターンで、DESIGN.mdを確定し、検証を通してready PRを作る。

## 共通のモジュール配置（親 #2750 の子タスク間の取り決め）

- 新設モジュールは `src/tasks/event_vlm/`。上位の `src/tasks/event_vlm/README.md` と、AGENTS.md のモジュール表への追記は、短窓・契約の子タスク #3135 が担当する。
- 他の子タスクは自分のサブパッケージ（例: `vlm_inputs/`、`web_events/`、`teacher/`、`domain_corpus/`）にREADMEを置く。上位READMEが先にmainに入っていれば、その表へ1行を追加する。まだ無い場合は、空の `src/tasks/event_vlm/__init__.py` だけを作り、上位READMEは作らない。
- 大容量の生成物は `data/event_vlm/<version>`（SFT）と `data/tennis_domain_corpus/<version>`（DAPT）に置く。campaignの作業出力は `outputs/event_vlm/...` に置く。いずれもgit管理しない。
- Codexを内部で並列起動するcampaignでは、`.agents/ops/lib/agents.conf` の `CODEX_MODEL` を使う。worker終了後も続く長時間の本体は `tl parent-local-jobs start` で起動し、job IDを `waiting: local` で宣言する。
- 費用について: 人間の合意により、Codexの週次利用枠を超えてもクレジットで継続してよい。ただし大規模投入の前にpilotで費用と品質を実測し、親へ報告して確認を受ける。

