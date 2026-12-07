[PR #3803](https://github.com/Motoki0705/tennis-lab/pull/3803) の「ローカル検証」を更新しました。検証済みHEADは `09f414a71af64746d5a4b7cc194352710d53a5a3` です。

- 編集ブラウザ回帰 `match_900` は1件合格、終了値0、15.67秒。
- 読取専用ブラウザ回帰 `match_901` は1件合格、終了値0、3.94秒。セットをまたぐサーブ順の警告も確認しました。
- 実データ `match_001` の読取専用確認は終了値0。画面とAPIの両方でラリー69件、書き出し済み69件、要確認0件、確定カウント69件でした。コンソールエラーとページエラーは各0件で、書込み用POST 5件はすべて403でした。
- `match.json` と人手注釈3ファイルのSHA-256は起動前後で全件一致しました。起動したサーバーはすべて停止しました。

スクリーンショットは `outputs/3782-browser-e2e/first/actual/match_001.png`、ハッシュ照合記録は同ディレクトリの `annotation-hashes.json` に保存しました。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3803,"head":"09f414a71af64746d5a4b7cc194352710d53a5a3","verification":[{"status":"passed","summary":"match_900の編集ブラウザ回帰1件、終了値0、15.67秒"},{"status":"passed","summary":"match_901の読取専用ブラウザ回帰1件、終了値0、3.94秒"},{"status":"passed","summary":"match_001の画面とAPIでラリー69件・書き出し済み69件・要確認0件・確定カウント69件。終了値0、コンソールとページのエラー各0件、書込み用POST 5件が403"},{"status":"passed","summary":"既存の試合・注釈JSON 4件のSHA-256が起動前後で一致。スクリーンショットと照合記録をoutputsに保存"}]}