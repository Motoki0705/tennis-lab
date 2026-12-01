# PR #2865: mainとの競合の解消

記録マージの停止の件は運用CLIの修正（PR #2878）で解消したが、PR #2865 がmainと競合して `mergeability_unknown`（GitHub上は CONFLICTING）になった。競合は `knowledge/nodes/tennis_scene/.sequence` だけで、他の記録PRが先にnode番号を使ったため。

1. 最新の `origin/main` を取り込み（merge）、競合を [knowledge-control skill](.agents/skills/knowledge-control/SKILL.md) の規則に従って解消する。このPRのnodeが他のnodeと番号やIDで重なる場合は、規則どおりに振り直し、参照（summary・索引・相互リンク）も合わせる。記録の内容は変えない。
2. 新しいHEADで、PR本文の実行証拠と同じ検証を再実行する（1分以上かかるので `parent.local_jobs start` で起動し、`waiting: local` を宣言する）。knowledge検証も通す。
3. pushし、PR本文の `## 実行証拠` の `head_sha` と結果を新しいHEADに合わせる。`Closes #2852` と `Refs #2743` は保つ。
4. 返すもの: 競合の解消内容（振り直したnode番号があればその対応）、新しい完全なHEAD、再検証の結果とローカルジョブID。PR CIは待たずに `state: "done"` を返す。
