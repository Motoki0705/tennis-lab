# 親からの修正依頼（PR #2822）

PR #2822 の内容は概ね受入可能。1点だけ直してほしい。

## 共有memoryの直接編集をこのPRから外す

- `.agents/skills/memory/SKILL.md` は「共有4層の追加・更新・削除はすべて専用CLI（`.agents/ops/shared_memory`）で公開する」と定め、JIT修復でも「新しい引用先は公開時点の `main` に存在するものを選ぶ」としている。このPRで `.agents/memory/decision/{ckpt-force-delete-policy,one-off-experiment-code-not-in-src,semantic-implementation-names}.md` を直接書き換えるのはこの規則に反する。
- 入口READMEに旧見出しの `<a name>` アンカーと `deployments.yaml` の文字列が残っているため、memory側の既存の引用（`knowledge/README.md#削除した成果物の記録` 等）は変更なしでも解決する（`shared_memory/markdown.py` はraw HTMLのアンカーも集める）。
- 3ファイルを基準commit（mainの版）に戻し、`PYTHONPATH=.agents/ops .venv/bin/python -m shared_memory validate`（または同等の検査）で戻した状態でも引用が解決することを確認する。memoryの引用先の更新は、マージ後に親が専用CLIで公開する。
- PR本文の「共有memory 3件の構造化引用も…切り替え」の記述を、上の扱い（このPRでは変更せず、マージ後に専用CLIで更新）に直す。

## 受け渡し

修正をcommit・pushし（pre-commitを通す）、PR番号・完全なHEAD・確認結果を報告して `state: "done"` を返す。CIの完了は待たない。
