{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3512,
  "outcome": "needs_parent",
  "head_sha": "6e486b5739bd5b7efa56fc2ee98206a9995ca4f9",
  "summary": "CI は main の共有メモリ更新に起因して失敗しました。DINO の観測記録の要約から、テストが求める「0.17秒前」と「heartbeat」が外れています。対象ファイルは #3512 の変更範囲外です。原因と検証結果を PR 本文に追記しました。",
  "verification": [
    "CI ログを確認しました。CPU tests (9) の失敗は test_dino_polling_observation_describes_the_measured_stop の1件で、集約ジョブ Python もその結果を受けて失敗しました。",
    "PR HEAD の対象 pytest は1件通過しました。CI が使った main f54bfbaeb3eacdcd3479c3eb88069f22557f8bf8 と統合コミット a94ee245fb2237594c675b692a219acc87368b89 のファイルで同じ検査を実行し、両方で失敗を再現しました。",
    "コード変更と追加の push はありません。修正後の main を使った PR CI は未実施です。"
  ],
  "parent_request": "main の共有メモリ要約と既存テストの不整合を別件として修正し、その反映後の main を使って #3512 の CI を再確認してください。"
}