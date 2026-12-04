資源採取を別プロセスに移し、ready PRを作成しました。HEADは `23a3c282b21769435c00a07e5ed4f770106dbb34`、ブランチは `codex/parent-3226-issue-3450-primary` です。 [PR #3458](https://github.com/Motoki0705/tennis-lab/pull/3458)

| 外部計時、各4回の平均 | 記録なし | 記録あり | 増加率 |
|---|---:|---:|---:|
| 変更前 | 9.150秒 | 14.106秒 | +54.16% |
| 変更後 | 8.351秒 | 8.379秒 | **+0.33%** |

変更後の平均差は2%以内です。組別では1組が+3.30%でした。記録の項目は一致し、固定mainの `clip_027` は `cached` となりました。artifact ID、execution key、配列5ファイル、記述JSON、store indexも一致しました。C1のレポートには変更前の負荷を追記しました。

関連118件とpush前規約164件が通過し、Ruff・mypyのpre-commitも成功しました。PRのCIは実行中です。実GPU込みの確認は #3304 に残ります。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47176312213) · [#3304](https://github.com/Motoki0705/tennis-lab/issues/3304)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}