`c9229c943` をpushしました。回帰925件、専用PostgreSQL 32件、push前検査275件が合格しています。

実データの両ビルドは専用DBの起動タイムアウトで停止しました。一時DBの削除を確認し、別の作業領域で起動・接続を検証してから、同じ入力で再開しました。全セルの比較と15セルの推定根拠を確認後、ready PRを作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T190027Z_778ec56149fb_i4508-trace-localdb"]},"pr":null,"head":"c9229c943a8f5408bda29c7fef433ccc32f9c519","verification":[{"status":"passed","summary":"対象HEADで回帰925件、専用PostgreSQL 32件合格。警告3件。"},{"status":"passed","summary":"push前の規約テスト275件合格、終了値0、255.64秒。リモートHEAD一致。"},{"status":"failed","summary":"実データ再ビルドは両モードとも入力監査後に専用PostgreSQL起動タイムアウト。削除確認後、作業ディスクで起動と接続に成功し、再検証ジョブを開始。"}]}