[PR #3125](https://github.com/Motoki0705/tennis-lab/pull/3125) を「人物時系列補正（#2743）の不採用と評価記録を knowledge に残す」に改題し、正式レビューへの対処と新HEADの実行証拠を追記しました。`Closes #2855` と `Refs #2743` は維持しています。

- 新HEAD `b32118f13405ec4c4506c89b7e4736b4feaa3c8f`、E6公開のrevert `9e6245dc96fdb5482abd0025415faad88be6e0fd`
- 差分は `knowledge/` 配下の42パスのみ。`src/`・`tests/` の差分は0件で、両worktreeの `src` 集合SHA-256は `03ab0ed93571178619a9915141069bac5b672205435c2557c557b80d08155d1f` で一致しました。[変更パス一覧](https://github.com/Motoki0705/tennis-lab/blob/b32118f13405ec4c4506c89b7e4736b4feaa3c8f/outputs/validation-2855/turn8-diff-paths.txt)
- 規約テスト112件成功、コマンド15.56秒。比較CLI・heading・stageの26件とruff・mypyも通過し、knowledge検証は827ノードでエラー・警告0件でした。

新HEADのCIは起動済みです。E6の再現に使う歴史的HEADをmainから辿れるよう、取り込みはmerge commit方式でお願いします。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}