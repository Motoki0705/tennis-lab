#3782 の実装をpushし、レビュー可能なPRを作成しました。`Closes #3782` の連携も確認済みです。 [実装PR #3803](https://github.com/Motoki0705/tennis-lab/pull/3803)

- ブランチ `codex/parent-3780-issue-3782-primary`
- HEAD `09f414a71af64746d5a4b7cc194352710d53a5a3`
- 人手注釈と切り出しを試合単位の配置に移行しました。`match_001` の時差4件、ラリー区間69件、確定カウント69件、試合設定は変換前と一致しました。映像・音声282本のSHA-256と旧入力353件のファイル一覧も一致しました。移行前Web用DBの統計3,412セルと主要14表を保存しました。 [変換・基準DBの記録PR #3796](https://github.com/Motoki0705/tennis-lab/pull/3796)
- 規約テスト418件、PostgreSQL検証15件、回帰再検証240件が合格しました。保存・書き出しの追加確認18件、再生テスト10件、Ruffとmypyも合格しました。保管scanの配置エラーは0件です。

PlaywrightによるブラウザE2Eは未実施です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3803,"head":"09f414a71af64746d5a4b7cc194352710d53a5a3","verification":[{"status":"passed","summary":"対象HEADのpush前規約テスト418件合格、261.54秒。専用PostgreSQL検証15件合格、警告1件、75.98秒。コミット時のRuff・mypy合格。"},{"status":"passed","summary":"回帰再検証240件、保存とHTTP書き出しの追加確認18件、再生テスト10件が合格。"},{"status":"passed","summary":"match_001の時差4件・区間69件・確定カウント69件・試合設定、映像と音声282本のSHA-256、旧入力353件のファイル一覧を照合し不一致0件。保管scanは配置エラー0件。"},{"status":"passed","summary":"移行前Web用DBの統計3412セルと主要14表を保存しハッシュ照合。記録PR #3796。"},{"status":"not_run","summary":"PlaywrightによるブラウザE2Eは未実施。"}]}