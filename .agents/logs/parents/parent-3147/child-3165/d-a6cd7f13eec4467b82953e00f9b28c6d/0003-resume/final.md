研究ループの子に実験を集約し、採用成果ごとの取り込みの子と付随記録PRを使う手順に修正しました。終了時は同じ記録ブランチから研究ループの子を閉じます。複数の主指標の採否規則も固定条件に加えました。

HEAD `e1ecfd95abfd1bbe5420b2aae1cc7eef7147231f`。skill・テンプレートの41件、既存CLIのE2E 5件、Ruff・mypyが通過しました。

取り込みから終了までを通す確認とpush前の規約テストは、ローカルの資源枠待ちです。成功を確認してから既存の [PR #3180](https://github.com/Motoki0705/tennis-lab/pull/3180) にpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T164742Z_33a884ce60a9_research-session-route-proof","20261201T164801Z_ba594df75636_research-session-routing-prepush"]}}