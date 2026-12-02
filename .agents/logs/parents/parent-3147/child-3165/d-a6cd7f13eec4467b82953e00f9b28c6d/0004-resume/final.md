[PR #3180](https://github.com/Motoki0705/tennis-lab/pull/3180) に修正をpushし、取り込み手順と検証結果を本文に反映しました。

全実験を「研究ループ」の子に集約し、採用成果は「取り込み」の子を閉じる実装PRと付随記録PRで取り込みます。記録ブランチはマージ後に `main` へ fast-forward して再利用し、終了時の記録PRが研究ループの子を閉じます。複数の主指標の採否規則も固定条件に加えました。

- ブランチ `codex/parent-3147-issue-3165-primary`、HEAD `e1ecfd95abfd1bbe5420b2aae1cc7eef7147231f`
- 既存CLIのE2E 5件と、名前付き委任から終了時のマージまでを通す確認1件が成功。
- skill・テンプレート41件、push前の規約テスト255件（78.26秒）、Ruff・mypyが成功。

GitHub CIは起動済みです。実データでの試験運用は別issueの対象です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}