"""Protocol shared by the local gateway and the Open WebUI plugin."""

VIDEO_COMMAND = "/video"
VIDEO_DRAFT = "/video-chat "
VIDEO_SETTINGS_PATH = "/video-settings"
SAMPLE_CHAT_DRAFT = "/sample-chat "
SAMPLE_CHAT_SETTINGS_PATH = "/sample-chat-settings"
VIDEO_MODELS = frozenset({"m2-base", "m2-a1-e03", "m2-mixed-e01", "m2-grpo-runA-e01"})
VIDEO_UNSUPPORTED = "このモデルでは自由会話は未対応です。M2 を選んでください。"
SECOND_VIDEO = "1つの会話に動画は1本です。2本目を試すには新しい会話を開いてください。"
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
UPLOAD_SIZE_ERROR = "動画は64 MiB以下の短いファイルを添付してください。"

# The preview and this footer are added by the filter after generation.
VIDEO_FOOTER = "\n\n<details>\n<summary>入力設定・来歴（Event VLM）"
SAMPLE_CHAT_FOOTER = "\n\n<details>\n<summary>入力サンプル・生成条件（Event VLM）"
