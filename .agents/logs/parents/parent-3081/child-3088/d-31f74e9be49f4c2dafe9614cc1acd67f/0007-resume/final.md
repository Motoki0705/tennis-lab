正式レビューのmajor 1件を修正し、同じブランチへpushしました。完全HEADは `eaf90f2e5dd96f82c79d916ed53446c504313557` です。 [PR #3100](https://github.com/Motoki0705/tennis-lab/pull/3100)

tennis-driveの `manifest-pins.json` を4取得単位の期待SHA-256の正本にしました。`download-tree --manifest-pins` は、承認済みcommitの値でDrive上のsidecarを照合し、そのsidecarで全ファイルの集合とSHA-256を検証します。登録値4件は、WSL・meiji-iaでの照合時に保存したsidecarとすべて一致しました。

実rcloneのテストを1件追加し、未登録パス、ファイルの変更、sidecarとファイルの同時変更を拒否することを確認しました。Drive CLI 56件（52.16秒）、push前の規約テスト115件（59.04秒）、pre-commitはすべて成功しました。結果はPR本文に記録済みで、CIは実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}