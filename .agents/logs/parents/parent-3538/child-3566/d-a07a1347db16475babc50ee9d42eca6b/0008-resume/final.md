管理 CLI を `src.tennis_web.backend.admin` に移し、[PR #3581](https://github.com/Motoki0705/tennis-lab/pull/3581) に push しました。branch は `codex/parent-3538-issue-3566-primary`、HEAD は `401027a0afaead80ee8804fcb0fcc7c5c5596eb5` です。README の実行コマンドも更新しました。

CI で失敗した逆向き import 検査は修正 HEAD で通過しました。Python 38件、frontend 単体12件、起動時検査6件、ブラウザ15件、型検査、lint、両モードのビルド、pre-commit、prepush 296件も成功しました。前の prepush でこの検査が選択されなかった理由と、今回の検証結果を PR 本文に記録しました。

実 Google OAuth は資格情報の設定後に確認します。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47515878120) と [Tennis Web CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47515878212) は起動済みです。完了確認は親に引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}