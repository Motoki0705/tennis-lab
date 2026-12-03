#3092 を実装し、ready PR を作成しました。CI は起動済みで、レビューと merge は親に引き継ぎます。 [PR #3166](https://github.com/Motoki0705/tennis-lab/pull/3166)

- Branch `codex/parent-3081-issue-3092-primary`
- HEAD `b18e383eeefbd9a634dbc4daf76e58f7b392a52e`
- ローカル検証はジョブ・環境 21 件（追加 15 件）、manifest pin 1 件、push 前規約テスト 120 件が成功しました。pre-commit も通過しました。

実機では、別ディレクトリから起動した Python が run 固有のソースを読み、A100 の行列積が成功しました。SSH と Drive の両方で `completed` を確認しました。bkill した別ジョブは 7 秒で終了し、Drive に `cancelled` とログを保存しました。取消時の GPU 採取に警告が 1 件ありました。初回の preflight 失敗後に修正して再検証し、試験 run と Drive の試験フォルダを片付けました。bootstrap 済みの試験環境は再利用できるよう残しています。 [#3092 の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3092#issuecomment-7316809851)

#3093・#3095 では、対象 commit と bootstrap 環境のロック・ビルド入力を照合し、`--input` に manifest pin 済みの Drive パス、`--outputs` に保存先を指定します。#3093 の再開は照合済み checkpoint と `--resume-of` を使います。実際の VPN 切断、小規模学習の復旧、実動画 E2E は後続で確認します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}