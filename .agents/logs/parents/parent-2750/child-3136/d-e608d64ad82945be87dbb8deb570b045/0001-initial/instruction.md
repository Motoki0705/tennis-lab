# #3136 Web映像に接触時刻と詳細イベントラベルを注釈する（今回のターンは pilot まで）

担当issue #3136 の本文が作業範囲と受入条件の正本。今回のターンでは次の4つを行い、`needs_parent` で返す。全件の投入は親の確認後に行う。

1. 棚卸し: `[local path]` の `annotated/processed/ball` の全clipについて、元動画・fps・解像度・長さ・channel・既存split（ball_detectionのstoreにsplitがあれば）を集計する。元データは読み取り専用で扱う。
2. 実行方式の決定: `src/tasks/annotation` の基盤（.agents/skills/annotation-workflow/SKILL.md）が使えるかを確認する。使わない場合は理由を書く。
3. 注釈ガイドとcampaign toolの実装: V4の定義（knowledge/runs/run-i2733-meiji-event-labels-v4/README.md）を正本とし、硬式での判定指針を追記したガイドを作る。1次注釈と独立監査のprompt、出力schema（`meiji_event_labels.v2` と同じ項目＋sport）、検証器、テストを作る。
4. pilot: channelが偏らないように選んだ数clip（目安6〜10clip）で、1次注釈→独立監査→裁定を実際に回す。費用（token・時間・attempt）、所要時間、監査での不一致率、少数クラスの出現数を測る。注釈を重ねた確認用動画を、pilotの各clipについて作る。

報告に含めるもの: 棚卸し表、全件の費用・所要時間の外挿、推奨する並列数、確認用動画のパス、注釈ガイドで判断に迷った点。

## 共通のモジュール配置（親 #2750 の子タスク間の取り決め）

- 新設モジュールは `src/tasks/event_vlm/`。上位の `src/tasks/event_vlm/README.md` と、AGENTS.md のモジュール表への追記は、短窓・契約の子タスク #3135 が担当する。
- 他の子タスクは自分のサブパッケージ（例: `vlm_inputs/`、`web_events/`、`teacher/`、`domain_corpus/`）にREADMEを置く。上位READMEが先にmainに入っていれば、その表へ1行を追加する。まだ無い場合は、空の `src/tasks/event_vlm/__init__.py` だけを作り、上位READMEは作らない。
- 大容量の生成物は `data/event_vlm/<version>`（SFT）と `data/tennis_domain_corpus/<version>`（DAPT）に置く。campaignの作業出力は `outputs/event_vlm/...` に置く。いずれもgit管理しない。
- Codexを内部で並列起動するcampaignでは、`.agents/ops/lib/agents.conf` の `CODEX_MODEL` を使う。worker終了後も続く長時間の本体は `tl parent-local-jobs start` で起動し、job IDを `waiting: local` で宣言する。
- 費用について: 人間の合意により、Codexの週次利用枠を超えてもクレジットで継続してよい。ただし大規模投入の前にpilotで費用と品質を実測し、親へ報告して確認を受ける。

