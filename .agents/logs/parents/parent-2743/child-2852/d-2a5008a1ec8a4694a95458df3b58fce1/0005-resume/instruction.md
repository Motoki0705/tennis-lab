# PR #2865: node番号の再採番とpush

mainのnode 112の重複は、#2742 のPR #2890（merge commit `e0c982f`）で解消した。身体配置診断のnodeが113になり、`knowledge/nodes/tennis_scene/.sequence` は113になった。

1. 最新の `origin/main`（`e0c982f` を含む）を取り込み、D0のnode `run-i2743-player-motion-d0` を **114** に振り直す（前ターンで113にしたものを変える）。`.sequence` を114にし、参照（summary・索引・相互リンク）も合わせる。記録の内容は変えない。
2. `kg_validate` と再現パス検査を新しいHEADで通す。前ターンのCPU再検証（ジョブ `20261129T075011Z_cf835471589f_i2852-d0-verify-merged`）からソースや記録の内容が変わらない場合は、その照合で足りる。変わった場合は再実行する（`parent.local_jobs start`）。
3. pushし、PR本文の `## 実行証拠` の `head_sha` と結果を新しいHEADに合わせる。`Closes #2852` と `Refs #2743` は保つ。
4. 返すもの: 新しい完全なHEAD、検証結果、PR本文の更新内容。PR CIは待たずに `state: "done"` を返す。
