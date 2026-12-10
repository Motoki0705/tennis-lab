Issue にない補足（担当親より）:

- 期限: 12/13 の MVP 受入の前に人間がもう一度試用するので、12/12 中に実機のスクリーンショットまで揃えることを目安にしてほしい。品質を優先し、間に合わない見込みになった時点で、理由と新しい見込みを報告してほしい。
- 土台: main `24e9d31f` 以降。#4221 は PR #4228、#4222 は PR #4264 で main に入っている。
  - 生成条件の上書きは `gateway/conditions.py` の `Options`・`resolve` が temperature・top-p・top-k・seed をすでに受け付けている。`resolve_video` は `{"temperature": 0.0, "top_p": 1.0, "top_k": 0, **overrides}` で動画の既定を greedy にしている。今回はこの既定を、思考の有無に合わせた Qwen 推奨値に変える。
  - 学習プロンプトの区間は `gateway/video_input.py` の `_plan` で、判定する瞬間の前後に半分ずつ取っている（`target_s` と `duration_s`）。`contact_question` がイベントの区間内の時刻とフレーム番号をプロンプトに入れる。
  - スラッシュ候補に出ない原因: `ui_plugins/__main__.py` の `_install_prompts` が `[local path]`・`[local path]` という command で登録している。
  - `[local path]` の後に自由に質問すると、フィルター（`ui_plugins/open_webui_filter.py`）が動画会話の経路に送り、添付がないので新しいチャットへ誘導するエラーになる。
  - `[local path]` の比較で RL Run A（`m2-grpo-runA-e01`）の登録条件は、学習時のサンプリング（T0.7・top-p 0.8・top-k 20・思考あり）。「評価」の推奨値は各モデルの登録条件を指す。
- 推奨値の出典: `[local path]` の 835〜838 行（Best Practices）。思考あり・一般 `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`、思考なし・一般 `temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`。
- 人間の試用環境が動いている。止めたり、ポートを奪ったりしないこと:
  - gateway `127.0.0.1:8000`、vLLM `127.0.0.1:8001`、Open WebUI `127.0.0.1:45881`、knowledge Web UI `127.0.0.1:3000`。試用の一式は `[local path]`（main の checkout から起動）。
  - vLLM は training queue の job `0-8203084273326279117_..._event-vlm-serving.job` で、GPU の `all` を 12/11 02:15 JST まで使う。あなたの GPU job は queue に入れて順番を待てばよい（キャンセルしないこと）。
  - 実機確認には別のポート（例 gateway 18xxx、vLLM 18xxx、Open WebUI 45xxx）を使う。
- 実機確認の環境（再利用してよい）:
  - vLLM の環境 `[local path]`。Open WebUI 0.14 の venv は `[local path]`。
  - 重みとデータは E: のミラー `[local path]`。M4・M5 のリプレイは `[local path]`。
  - #4222 の実機確認一式（`gateway.json`、`engine.json`、golden-a1 の照合）は `[local path]`（`gpu-4/`、`repair-61805b6e/`）。
  - Open WebUI の新規 DATA_DIR の初回起動はマイグレーションで3分を超えることがある。GPU job を始める前に Open WebUI の準備を済ませておくと、GPU の時間を無駄にしない。
- 人間の決定の要点（#3911 合意 revision 5、2026-12-11）: 生成条件は推奨値をクリックで選べ、自由入力もできる。既定は `[local path]` が評価、自分の動画と自由会話が思考の有無に合わせた Qwen 推奨値。区間の開始・終了とイベント時刻をプログレスバーで指定する（P4 を置き換え）。区間の最長4秒・上限 8,192 token・1会話1本の動画は変えない。Open WebUI 本体は改変しない。
