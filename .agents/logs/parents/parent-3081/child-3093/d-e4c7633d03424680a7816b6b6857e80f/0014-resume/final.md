#3258 の major 2件に対応し、実行証拠を新しい HEAD `b1ea23552faf1a79a6fbe158de27972b5c24db66` に更新しました。レビュー対応の差分はナレッジノードと同梱スクリプトの2ファイルです。[PR #3258](https://github.com/Motoki0705/tennis-lab/pull/3258)

- **再現手順**　VPN 試験の2エポックと、復旧試験の初回・再開の3エポックを選べるようにしました。3経路の引数を Drive の `command.sh` と照合しました。再開時は checkpoint の SHA-256 と内部 step 2,210 を確認してから、実機記録の最終 step 3,315 まで進む設定です。
- **回収ログ**　`stdout.log` と `stderr.log` のバイト数・SHA-256 を当時の回収記録で再照合し、ノードから引用しました。[#3093 の照合記録](https://github.com/Motoki0705/tennis-lab/issues/3093#issuecomment-7365789618)

最新の main を取り込んだ HEAD で、ナレッジ852ノードはエラー・警告ともに0件でした。`bash -n`、`git diff --check`、対象テスト2件（2.80秒）、push 前の規約テスト128件（81.53秒）が成功しました。pre-commit の Python 対象は0件で、push 後の CI 起動を確認しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}