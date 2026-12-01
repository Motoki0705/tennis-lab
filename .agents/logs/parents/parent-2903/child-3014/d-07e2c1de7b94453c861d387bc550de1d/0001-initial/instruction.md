# 担当: #3014 記録専用PRの実行証拠の節の書式を、Skillと診断で一意に伝える

## 前提として読むもの
- 担当の子issue #3014 の本文。対象・対象外・受入条件はそこにある（`gh issue view 3014`）。
- `.agents/skills/parent-session/references/workers.md#ナレッジ記録prの作成` と、同じディレクトリの `review.md#記録専用prをマージする`。
- `.agents/ops/review/knowledge_evidence.py` の `_execution_body` と、それを試す既存の試験（`git grep -n "実行証拠" tests` で探す）。

## 全体の前提
- 静かな fallback を作らない。判定の条件は変えずに、エラーの文言を原因で分ける。
- 同じ事柄を2か所に書かない。
- 変更は小さく保つ。

## 作業
1. #3014 の受入条件を満たすように、Skill の文言とエラーの文言を直す。
2. 試験を書く。
   - エラーの文言の3つの場合: 節が無い、JSON のコードブロックが無い、ブロックの外に文字がある。
   - Skill の説明と parser の条件の一致を、文書の試験で確かめる。
3. 関係する試験、文書の試験（`tests/e2e/agents_ops/test_agents_docs.py` など）、pre-commit を通す。
4. commit・push して、ready PR を作る。
   - PR 本文は日本語で、`Closes #3014` を書く。受入条件ごとに証拠を書く。
   - 末尾は「🤖 Generated with [Claude Code](https://claude.com/claude-code)」にする。

## 守ること
- ホストの `[local path]`・`[local path]`・systemd・メイン checkout は変えない。共有 `.venv` を `uv sync` しない。
- 親CLIは `tl parent ...` で使う。

## 返すもの
PR 番号、完全な HEAD、直した内容、試験の結果。PR CI の完了は待たずに `state: "done"` を返す。
