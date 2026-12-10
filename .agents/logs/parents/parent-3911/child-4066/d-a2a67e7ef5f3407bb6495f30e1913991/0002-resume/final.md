[#4066 に PoC 結果・採点案・各15分の試用手順を投稿しました。](https://github.com/Motoki0705/tennis-lab/issues/4066#issuecomment-7554027849)

- **Open WebUI v0.14.0** はプラグインによるサンプル指定と条件の書き換え、応答内の動画再生と iframe、2モデルの横並びを実機で確認しました。標準添付で送られたのは MP4 のファイル参照でした。
- **LibreChat v0.8.9** は標準添付で元 MP4 をそのまま送信し、2モデルを横並びにできました。プラグインは元の要求に文脈を追加する挙動でした。正規形の直接入力と YAML の固定条件で C3 の入力スキーマを通過しました。任意の設定項目の表示と、応答内の動画・iframe のローカル描画は未確認です。

val 2件の標準添付は、両 UI とも評価側の L2 と不一致でした。G1 通過時の採点案は **Open WebUI 83点、LibreChat 69点**です。G1 の確定は C3 の4モデル実配信 L2 照合を待ちます。 [C3 の進捗](https://github.com/Motoki0705/tennis-lab/issues/4067#issuecomment-7553920808)

Docker イメージの取得がタイムアウトしたため、公式の Python パッケージと npm ソースで WSL2 上の実測を行いました。Windows 側からの接続は未実測です。証拠120ファイルは指定パスの E: 側にコピーし、SHA-256 を照合しました。 [照合一覧]([local path])

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":null,"head":null,"verification":[{"status":"passed","summary":"全9候補と自作基準線の比較、実機PoC、条件付き採点案、試用手順を #4066 に投稿して本文を照合"},{"status":"passed","summary":"2候補の認証付きloopback運用と外部スタブ接続、標準添付4経路のL1/L2差分、2モデル横並びを確認"},{"status":"passed","summary":"Open WebUIのFilter経由とLibreChatの直接入力経由の採取本文がC3 HEAD 5dc2bd8794da20140de574010ad789b8717884b7の入力スキーマを通過"},{"status":"failed","summary":"LibreChatのUserPromptSubmitフックは本文置換を行えず、追加メッセージによってC3のサンプル指定検証に失敗"},{"status":"passed","summary":"証拠120ファイルのE:ミラーをSHA-256で照合"},{"status":"not_run","summary":"最終G1判定に必要なC3の4モデル実配信L2照合はC3で未実施"}]}