#2783 のcourt・ball移設とボール三角測量の分離を完了し、ready PRを作成しました。旧12モジュールを削除し、有効な旧参照が0件であることを確認しました。キャッシュidentityの差分と再計算範囲はPR本文に記載しました。 [PR #2794](https://github.com/Motoki0705/tennis-lab/pull/2794)

- Branch `codex/parent-2756-issue-2783-primary`
- HEAD `9798a7a6837c751f18283ad4b1b37969524bfa29`
- Base `codex/parent-2756-issue-2782-primary`（#2791 の `23bcb7016565665cc0c302ce58a16ecf313bdad1`）

初回の広域回帰は1,696件が通過し、旧importで収集エラーが1件発生しました。修正後はバッチ処理を含む関連39件とアーキテクチャ境界18件が通過し、Ruff・mypyも通過しました。保存済み成果物13件の読込と、互換manifest 12件のバイト一致も確認しました。

最終HEADでの全対象一括再実行と実モデルによる再推論は未実施です。PR CIは起動済みです。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}