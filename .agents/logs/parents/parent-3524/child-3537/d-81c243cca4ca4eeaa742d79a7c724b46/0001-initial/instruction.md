# #3537 完了済み比較・評価コードの調査（読み取り専用）

担当issue #3537 の本文に従って調査する。親は #3524、前段の棚卸しは #3526 のコメント（https://github.com/Motoki0705/tennis-lab/issues/3526#issuecomment-7432426702）。コード・テスト・文書は変更しない。
- #3526 の調査で使ったscriptが `.claude/worktrees/parent-3524-issue-3526-primary/.tmp-issue-3526-inventory/` にある。再利用してよい（読み取りのみ）。
- 単位ごとに、ユーザーへそのまま提示できる「何のためのコードか・なぜ不要と言えるか（または言えないか）・消したら何が起きるか」を平易な日本語で書く。
- 表を #3537 にコメントとして残し、最終行は `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}`。
- 判断材料が得られない単位は「不明」とし理由を書く。推測で埋めない。
