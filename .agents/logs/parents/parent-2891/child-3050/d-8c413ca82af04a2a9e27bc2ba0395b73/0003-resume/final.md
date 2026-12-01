正式レビューのmajor 3件を修正し、[ready PR #3078](https://github.com/Motoki0705/tennis-lab/pull/3078) にpushしました。ブランチは `codex/parent-2891-issue-3050-primary`、HEADは `1b39eef43fbc22b09ea3b12d3bc8a7aef96986ce` です。

3件とも修正前のHEADで再現し、修正後に同じテストが通りました。

- **世代をまたぐ公開再開**。修正前は `unexpected_commit_parent` で停止しました。固定baseを指す公開branchを旧worktreeの復旧経路に引き継ぎ、新版→旧版→新版の再開で、固定baseを唯一の親とするcommitからPR作成・mergeが各1回で完了しました。
- **古い子数要約**。修正前は別repoの子がいても事前検査が通りました。取得省略を取り消し、正式な子一覧を取得して終了値2で拒否することを確認しました。省略による短縮値はPR本文から削除しました。
- **担当交代後の公開試行**。修正前は旧担当の公開試行が判断記録に残りました。修正後は `log_owner_mismatch` で停止し、後続journalの内容と公開試行の判断記録が変わらないことを確認しました。

取り消し後のHEADで、5委任の公開を実Gitと一時bare remoteで前後3回ずつ測りました。公開時間の中央値は **6.804秒 → 2.110秒（69.0%短縮）** で、全試行で5件の `saved_to_main` を確認しました。

ローカルテスト449件とpre-commitが通過し、[新HEADのCI起動](https://github.com/Motoki0705/tennis-lab/actions/runs/46584201275)を確認しました。実運用での両操作の前後比較はマージ後の親作業として残っています。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}