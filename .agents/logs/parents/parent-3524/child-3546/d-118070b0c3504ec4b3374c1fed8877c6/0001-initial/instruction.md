# #3546 tennis_sceneの後方互換コードの調査（読み取り専用）

担当issue #3546 の本文に従って調査する。コード・テスト・文書は変更しない。前段の調査 #3526・#3537 のscriptは `.claude/worktrees/parent-3524-issue-3526-primary/.tmp-issue-3526-inventory/` にあり、読み取りで再利用してよい。
- 検索の手がかり: `rg -n -i "legacy|compat|deprecated|migrat|backward|old_|_v1\b|_v2\b|schema_version|version ==|alias"`、`pipeline/provenance/` の互換表と互換JSON、`TENNIS_SCENE_REMOVED_MODULES` などの境界検査、READMEの「旧形式」「互換」の記述。
- 旧形式のデータの現存は、repo内（tests/fixtures、knowledge の manifest・pin・固定記録）で確認できる範囲で判定する。Drive・ローカル成果物は、記録（knowledge・README・issue）から読み取れる範囲に留め、確認できなければ「不明」とする。
- 項目ごとに、ユーザーへそのまま提示できる平易な日本語で「何のための互換か・なぜ不要と言えるか（言えないか）・消したら何が読めなくなるか」を書く。
- 表を #3546 にコメントとして残し、最終行は `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}`。
