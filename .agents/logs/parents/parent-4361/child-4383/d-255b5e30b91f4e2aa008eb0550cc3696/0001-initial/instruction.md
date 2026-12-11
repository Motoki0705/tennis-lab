## 親からの補足

- 読書ライブラリの保存先は #4382（PR #4389）で `knowledge/reading_library/`（`papers/`・`notes/`・`relations/`）に決まった。登録CLIは `.agents/skills/knowledge-control/scripts/kg_reading.py`（`add-paper`・`add-note`・`add-relation`・`record-reading`・`record-adoption`）、検証は `kg_validate.py`。自動マージの範囲判定はこのパスの前方一致を使ってよい。
- 入口は、Claude Code の任意のセッション（メインcheckoutにいることが多い）から呼ばれる。AGENTS.md の規則どおり、メインworktreeのファイルは変えず、作業用のworktreeは `.claude/worktrees/` 配下に作る。
- 既存の限定例外（worker_logs・decision_logs）は親ごとのログ公開に結び付いている。読書ライブラリの登録は親issueに属さない会話からも来るので、親の担当や正式レビューに依存しない経路にしてほしい。
- 読書ライブラリは公開されるので、テスト用の論文カードやメモを実際の main に入れないこと。登録の通し確認は一時repoか fake gh で行う。実際の main への1件目の反映は、ユーザーが登録を頼んだときに親が確認する。受入条件1の証拠は一時repoでの通し確認とし、PR本文にその旨を書く。
