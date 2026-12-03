# #3134 指定4VLMの動画入力仕様と視覚token数を実測する

担当issue #3134 の本文が作業範囲と受入条件の正本。親 #2750 §6.1 の4モデルが対象。

補足:
- まず4つのHF repoが存在し、指定のcheckpointを取得できるかを確認する。存在しない、gatedで取得できない、仕様が本文の前提と違う場合は、他のモデルに置き換えずに事実を `needs_parent` で返す。取得できるモデルの作業は進めてよい。
- 重みファイル（safetensors等）はダウンロードしない。`allow_patterns` などでtokenizer・processor・config・chat templateだけを取得する。
- 計測入力は multiview-v4 の実イベント窓。窓の切り出しコードは #3135 が並行して作るので、ここでは計測用に最小限の読み出しだけを書き、#3135 の実装と重複する汎用コードは作らない。
- 成果は、utilityの実装PR（テスト付き）と、knowledge記録。記録の置き方は parent-session の「ナレッジ記録PRの作成」に従う。

## 共通のモジュール配置（親 #2750 の子タスク間の取り決め）

- 新設モジュールは `src/tasks/event_vlm/`。上位の `src/tasks/event_vlm/README.md` と、AGENTS.md のモジュール表への追記は、短窓・契約の子タスク #3135 が担当する。
- 他の子タスクは自分のサブパッケージ（例: `vlm_inputs/`、`web_events/`、`teacher/`、`domain_corpus/`）にREADMEを置く。上位READMEが先にmainに入っていれば、その表へ1行を追加する。まだ無い場合は、空の `src/tasks/event_vlm/__init__.py` だけを作り、上位READMEは作らない。
- 大容量の生成物は `data/event_vlm/<version>`（SFT）と `data/tennis_domain_corpus/<version>`（DAPT）に置く。campaignの作業出力は `outputs/event_vlm/...` に置く。いずれもgit管理しない。
- Codexを内部で並列起動するcampaignでは、`.agents/ops/lib/agents.conf` の `CODEX_MODEL` を使う。worker終了後も続く長時間の本体は `tl parent-local-jobs start` で起動し、job IDを `waiting: local` で宣言する。
- 費用について: 人間の合意により、Codexの週次利用枠を超えてもクレジットで継続してよい。ただし大規模投入の前にpilotで費用と品質を実測し、親へ報告して確認を受ける。

