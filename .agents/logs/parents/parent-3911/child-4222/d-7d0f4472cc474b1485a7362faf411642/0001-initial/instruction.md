Issue にない補足（担当親より）:

- 期限: 12/15 中に実機のスクリーンショットまで揃えることを目安にしてほしい（12/13 の MVP には含まれない。人間には 12/15 ごろと伝える）。品質を優先し、間に合わない見込みになった時点で理由と新しい見込みを報告してほしい。
- 土台: #4221 は PR #4228 で main にマージ済み（merge commit `c95b0dbb4e789f8b7b88041ff722abe1702bb00a`）。
  - gateway が `[local path]` で埋め込みの HTML を配り、フィルターが `embeds` イベントで先頭のモデル列に出す。埋め込みは `postMessage` の `input:prompt:submit` でチャットへ送る。入力設定の埋め込み画面も、この仕組みを使い回せる（`gateway/picker.py`、`gateway/sample_picker.html`、`ui_plugins/open_webui_filter.py`）。
  - プレビューのカメラ番号は `gateway/media.py` の `labeled_previews`。自分の動画は1カメラなので「cam0」などの表示も同じ規則で出す。
  - 既存の `[local path]`・`[local path]`・`[local path]` の挙動（B1 の修正で、リプレイ列を含む構成は val だけを出す）を壊さないこと。
- 担当親が確認した事実（方式は任せる）:
  - Open WebUI 0.14 は、設定「Keep videos for multimodal processing」で添付動画を保存するが、モデルへは渡さない。フィルターがファイルを読んで gateway に送る必要がある。
  - 配信の profile は max_model_len 8,192、limit_mm_per_prompt の video 2、max_num_seqs 1。リクエストは1本ずつ処理されるので、4モデルの比較は順番に推論する（6列比較で4モデル約21〜26秒）。
  - token の目安: ceil((秒×fps+1)[local path]) × round(幅[local path]) × round(高さ[local path])。640×360 では2フレームで220 token。テキスト部は約153 token。実測は2カメラ×2秒で4,113 token。
  - テニス（1カメラ）の学習時の入力設定は `src/tasks/event_vlm/sft/chat.py` の WEB_SETTINGS（前後1.0秒、8 fps、cam0、640×360）。プロンプトの本文は学習・評価と同じコードで作る。
- 実機確認の環境:
  - #4221 のワーカーの実機確認一式が `[local path]` にある（`gateway.json`、`engine.json`）。Open WebUI 0.14 の venv は #4069 のもの（`[local path]`）。再利用してよい。
  - #4221 の初回の GPU job では、Open WebUI の SQLite マイグレーション中に起動待ちが210秒を超え、vLLM ごと止まった。GPU job を始める前に Open WebUI の準備を済ませておくと、GPU の時間を無駄にしない。
  - training queue は 12/10 17:30 時点で空いている。人間が #4221 の選択画面を試用するときも同じ queue で vLLM を使うので、GPU job は必ず queue に入れて順番を待つ。
- 人間の決定の要点（#3911 合意 revision 4）: 自分の動画は数秒・1カメラ・ブラウザから添付。自由会話は M2 の4モデルだけ。結果は体感できれば十分で、集計や再実行の仕組みは要らない。P1〜P6 は構想ページのとおり確定。
