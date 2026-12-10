#4180の実装を `cee9e0069a45e60d79ef3e91e5082a18b5f7cd2a` にコミットしました。影響範囲の65件と、pre-commitのruff・mypyが通過しました。

実データ3クリップの複製では、Windows側の `localhost` から画面と映像を取得し、人が保存したものと同じ3件をHTTPで保存できました。公開側のファイルは置き換わり、ハードリンクされていた初期レビューは空の履歴を保持しています。[#4180の進捗記録](https://github.com/Motoki0705/tennis-lab/issues/4180#issuecomment-7573466135)

同じ起動で統計が完了するかを独立ジョブで検証中です。結果の回収後に検証記録とWindowsブラウザでの確認手順を確定し、push前検証を経て #4126 のブランチをbaseにドラフトPRを作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261210T025759Z_f6817206aea0_issue-4180-windows-e2e"]},"pr":null,"head":"cee9e0069a45e60d79ef3e91e5082a18b5f7cd2a","verification":[{"status":"passed","summary":"対象コミットで回帰テスト65件とpre-commitのruff・mypyに合格"},{"status":"passed","summary":"Windowsから実データ3件のレビューをHTTP保存し、公開ファイルの置換と作業コピーの内容保持を確認"},{"status":"not_run","summary":"同一起動の統計完了は独立ジョブで実行中、push前規約テストとWindowsブラウザでの目視は未確認"}]}