PR #3295 をreadyのまま更新し、`Closes #3275` を残しました。branch `codex/parent-2750-issue-3275-primary` のHEADは `dafee506cd0fa8ec957b717336b369da7bf270a3` です。 [PR #3295](https://github.com/Motoki0705/tennis-lab/pull/3295) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46957891131)

関連不足と不要な個人識別情報だけを理由とする群を除き、保存済み判定から再集計しました。 [再集計手順](https://github.com/Motoki0705/tennis-lab/blob/dafee506cd0fa8ec957b717336b369da7bf270a3/knowledge/runs/run-i3275-wide-text-pilot/comparison-recount.md)

| 層 | 欠陥群／判定可能群 | 片側95%上限 |
| --- | ---: | ---: |
| 硬式・日本語 | 16／55 | 40.77% |
| 硬式・英語 | 21／57 | 48.57% |
| ソフト・日本語 | 4／8 | 80.71% |
| ソフト・英語 | 5／8 | 88.89% |

独立再判定した採用候補47節のうち、未確認の4節を除く**43節中40節で合否が一致**しました（93.02%）。受入済み本文は0トークンです。広い本文の拡張と再監査を保留し、#3151の固定対象から外す判断を記録しました。再開には新しい設計・予算・事前登録が必要です。 [親の判断](https://github.com/Motoki0705/tennis-lab/issues/3275#issuecomment-7356836869)

関連pytestは115件通過（4.05秒）、knowledge検査はエラー・警告0件でした。変更はMarkdown 2件で、pre-commitのruff・mypyは対象なし、push前規約テストは指示に従い省略しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}