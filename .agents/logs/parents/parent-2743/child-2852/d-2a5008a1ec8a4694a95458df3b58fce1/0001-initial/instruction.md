# #2852 引継ぎ: D0記録PR #2836 の成果を子Issueの成果として出し直す

#2743 は単独Issueから親Issueへ移り、D0の原因診断と評価manifestの記録は子 #2852 になった。前任の担当が branch `codex/parent-2743-issue-2743-primary` で記録専用PR #2836（HEAD `db462cb8736fed46d53509a1f5b613c1c897d8b7`）を作成済み。あなたの担当branchは、そのHEADから作られている（同じcommitを含む）。運用上、担当ごとに専用branchが必要なため、成果をこのbranchのPRとして出し直す。

1. Issue #2852 の本文（目的・範囲・対象外・Acceptance checklist）と親 #2743 の「全体方針・合意事項」を読み、記録と照合する。最後の項目（記録PRのmerge）以外の受入条件ごとに、満たしているか、根拠となる記録ファイルはどれかを確かめる。不足や誤りがあれば、knowledge配下の範囲で修正してcommitする（srcは変更しない）。
2. このbranchをpushし、[ナレッジ記録PRの作成](.agents/skills/parent-session/references/workers.md#ナレッジ記録prの作成) に従って記録専用のready PRを作る。本文はPR #2836 の本文を引き継ぎ、先頭を `Closes #2852`、次の行を `Refs #2743` とする。`## 実行証拠` のJSONの `head_sha` は、新しいPRのHEADに合わせ、その HEADで検証を再実行して結果を記す。本文の末尾に「PR #2836 の内容を、子Issue #2852 の担当branchから出し直したもの」と一文書く。
3. PR #2836 は閉じない（親が閉じる）。
4. 1分以上かかる処理は `parent.local_jobs start` で起動し、`waiting: local` を宣言する。
5. 返すもの: 受入条件ごとの照合結果、修正の有無と内容、新しいPRの番号と完全なHEAD・実行証拠。PR CIは待たずに `state: "done"` を返す。
