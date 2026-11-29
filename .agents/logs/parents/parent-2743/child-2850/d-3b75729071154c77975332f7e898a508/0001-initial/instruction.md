# #2850 引継ぎ: 実装PR #2847 の成果を子Issueの成果として出し直す

#2743 は単独Issueから親Issueへ移り、後段処理の実装は子 #2850 になった。前任の担当が branch `codex/parent-2743-issue-2743-impl` で実装PR #2847（HEAD `97733a9169c0093ba85710765c1249597c167137`）を作成済み。あなたの担当branchは、そのHEADから作られている（同じcommitを含む）。運用上、担当ごとに専用branchが必要なため、成果をこのbranchのPRとして出し直す。

1. Issue #2850 の本文（目的・範囲・対象外・Acceptance checklist）と親 #2743 の「全体方針・合意事項」を読み、差分（`git diff origin/main...HEAD`）と照合する。受入条件ごとに、満たしているか、根拠となるテスト・実行記録はどれかを確かめる。不足や誤りがあれば、範囲内で修正してcommitする（renderer・Blender export・標準pipelineの組込は対象外）。
2. このbranchをpushし、ready PRを作る。本文はPR #2847 の本文を引き継ぎ、先頭を `Closes #2850`、次の行を `Refs #2743` とする。修正した場合は該当の記述と実行証拠を更新する。本文の末尾に「PR #2847 の内容を、子Issue #2850 の担当branchから出し直したもの」と一文書く。
3. PR #2847 は閉じない（親が閉じる）。
4. 1分以上かかる処理は `parent.local_jobs start` で起動し、`waiting: local` を宣言する。
5. 返すもの: 受入条件ごとの照合結果、修正の有無と内容、新しいPRの番号と完全なHEAD。PR CIは待たずに `state: "done"` を返す。
