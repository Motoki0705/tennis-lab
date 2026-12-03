E6のCLI公開を `9e6245dc96fdb5482abd0025415faad88be6e0fd` でrevertし、mainを取り込みました。新HEADは `b32118f13405ec4c4506c89b7e4736b4feaa3c8f` です。変更は `knowledge/` 配下の42パスで、`src/`・`tests/` の差分は0件です。[変更パス一覧](https://github.com/Motoki0705/tennis-lab/blob/b32118f13405ec4c4506c89b7e4736b4feaa3c8f/outputs/validation-2855/turn8-diff-paths.txt)

両worktreeのPythonソース1,982件が一致し、`src` 集合SHA-256はともに `03ab0ed93571178619a9915141069bac5b672205435c2557c557b80d08155d1f` でした。比較CLI・heading・stageの26件とruff・mypyが通過し、knowledge検証は827ノードでエラー・警告0件でした。記録にはrevertの理由と、E6の再現に固定test時点のcheckoutを使うことを追記しました。

push前の規約テストを起動しました。結果確認後に同じbranchへpushし、[PR #3125](https://github.com/Motoki0705/tennis-lab/pull/3125) のタイトル・本文・実行証拠を新HEADに更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T143636Z_d09f8b350621_i2855-source-parity-prepush"]}}