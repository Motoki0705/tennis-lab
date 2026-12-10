Issue にない補足（担当親より）:

- 期限: 12/12 中に実機のスクリーンショットまで揃えてほしい。12/13 に担当親が受入確認する。
- 実装の手がかり（担当親が確認した事実で、方式は任せる）:
  - Open WebUI 0.14 は、tool・action が返す HTMLResponse をチャット内に埋め込んで表示する。`open_webui/utils/actions.py` と `utils/middleware.py` の `process_tool_result` の Rich UI embeds を参照。
  - 2・3・4カメラの配置規則は `src/tasks/event_vlm/camera_layout.py`（`layout_for_camera_count`・`compose_multiview_frame`・`describe_camera_layout`）にある。規則を再実装せず、これを使ってほしい。
  - プレビューの MP4 は `src/tasks/event_vlm/serving/gateway/media.py` で作っている。
- 実機確認の環境: #4069 のワーカーが作った Open WebUI 0.14 の venv と設定が `[local path]` にある（`open-webui/`、`gpu-retry/gateway.json`、`engine.json`）。再利用してよい。担当親が人間の試用に使った gateway と Open WebUI（ポート 8000・45881）は停止済みで、ポートは空いている。
- training queue は 13:30 時点で別の親（#4181）の job が実行中と待機中にある。GPU job は queue に入れて順番を待ってよい。待ち時間が期限を危うくしそうなら、早めに状況を報告してほしい。
- 人間は今日の試用で「判定したいイベントを具体的に選びたい」と言っている。選択画面の使いやすさは、実データで人間が操作する前提で確かめてほしい。
