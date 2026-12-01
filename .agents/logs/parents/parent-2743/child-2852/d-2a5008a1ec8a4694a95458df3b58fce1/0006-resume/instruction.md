# PR #2865: node番号を116へ振り直してpush

前ターンのあと、mainに他の親の記録nodeが2件入った（`000114-run-i2775-player-identity-cache-regression.md`、`000115-run-meiji-ball-selector-comparison.md`）。`knowledge/nodes/tennis_scene/.sequence` は115。このためPR #2865 のnode 114はまた重複している。

1. 最新の `origin/main` を取り込み、D0のnode `run-i2743-player-motion-d0` を **116**（取り込んだmainの `.sequence` +1。取り込み時点で115より大きければ、その値+1）に振り直す。`.sequence` を同じ値にし、参照（summary・索引・相互リンク）も合わせる。記録の内容は変えない。
2. 新しいHEADで `kg_validate`（base は取り込んだmain）と再現パス検査を通す。ソースと記録の内容が前回の検証から変わらなければ、前回のCPU再検証の結果を引き継いでよい。
3. pushし、PR本文の `## 実行証拠` の `head_sha` と結果を新しいHEADに合わせる。`Closes #2852` と `Refs #2743` は保つ。
4. 返すもの: 新しい完全なHEAD、使った番号、検証結果。PR CIは待たずに `state: "done"` を返す。
