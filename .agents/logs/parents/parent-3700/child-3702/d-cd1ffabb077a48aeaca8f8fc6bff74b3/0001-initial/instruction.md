子Issue #3702 を担当し、受入条件を満たす ready PR（`Closes #3702`）を作ってください。進め方・実現方法は任せます。

子Issueにない文脈:

- 実環境のstateは `[local path]` 配下（進行は `parent-sessions/progressions/`、候補の状態は `runtime/status.json`）。読み取り専用で扱い、検証には写しを使ってください。
- 現在有効な世代はCIゲート撤去前の版です。worktreeのコードを試すときは `tl --dev <worktree> <entry>` のように明示した開発起動を使ってください。
- このPRがマージされるまで、mainの運用コードは有効化されません。マージ後に世代が有効化されたことの確認は親が行います。
