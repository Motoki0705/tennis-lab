Windows 版 LM Studio 0.4.30 Build 2 の試用手順と GUI チェックリストを #4066 に追記しました。15分は取得済みのインストーラーを開いてからの目安です。最小 Generator のソースと ZIP を配置し、E: ミラーと143件のファイル一覧・SHA-256 が一致しました。 [#4066 の追記](https://github.com/Motoki0705/tennis-lab/issues/4066#issuecomment-7555141587) · [試用 ZIP]([local path])

WSL2 では SDK 2.1.0 を使い、Node.js 22.21.1 と 24.14.1 の両方で型検査とビルドに合格しました。スタブで捕捉した2件の要求から、C3 のパーサーがサンプルIDと生成条件を読み取れました。Windows PowerShell からも WSL2 上のスタブのモデル一覧を取得できました。

公式 llmster の取得が完了せず、CLI での読み込みは未確認です。Windows App からの送信、MP4・fps・区間、横並び、思考、HTML・動画、設定表示は人間の試用項目に含めました。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":null,"head":null,"verification":[{"status":"passed","summary":"WSL2のNode.js 22.21.1と24.14.1で型検査・ビルドに合格。スタブ捕捉2件をC3のパーサーで照合"},{"status":"passed","summary":"Windows PowerShellからWSL2のモデル一覧を取得し、試用ZIPを展開"},{"status":"passed","summary":"#4066の追記を読み戻し、E:ミラー143件のファイル一覧とSHA-256を照合"},{"status":"not_run","summary":"公式llmsterの取得が完了せずCLI読み込みは未確認。Windows GUIと稼働中のC3への送信は試用で確認"}]}