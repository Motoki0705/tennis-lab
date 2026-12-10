#4198 のブランチに `main` を取り込み、競合を解消しました。knowledge ノードは #4193 の予約分と重ならない `000236` に移しました。[PR #4198](https://github.com/Motoki0705/tennis-lab/pull/4198)

人による確認では、ブラウザで3件を保存したあと、同じ起動が統計3,240セルを生成し、終了値0で完了しました。GTハッシュと統計の内訳は #4033 のレビュー済み実行と一致しました。保存から完了まで304.4秒で、目録更新までのファイル時刻差は227.845秒でした。この結果をknowledgeに記録し、PR本文の更新を用意しました。

取り込み後のコミットでpre-commitが通過しました。関連テストとpush前規約テストを独立ジョブで実行しています。通過後にpushし、PR本文を更新してreadyにします。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261210T095748Z_85a6388c9a43_issue-4180-main-verification"]},"pr":4198,"head":"9a57cf059fc8c169dc47d556902e81b749650e31","verification":[{"status":"passed","summary":"人によるWindowsブラウザ保存で3件確認。終了値0、統計3,240セル、GTハッシュと状態別件数は#4033と一致し、専用DBはremoved"},{"status":"passed","summary":"mainとの競合解消後に分析ビルドの単体テスト9件、knowledge検査、pre-commitのruff・mypyに合格"},{"status":"not_run","summary":"取り込み後HEADの関連テストとpush前規約テストは独立ジョブで実行中"}]}