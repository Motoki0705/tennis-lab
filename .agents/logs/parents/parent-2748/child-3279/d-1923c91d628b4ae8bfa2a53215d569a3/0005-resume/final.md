レビューの major 3件を修正し、同じ ready PR に push しました。 [PR #3313](https://github.com/Motoki0705/tennis-lab/pull/3313)

- `8917480ef` 点は参照フレームを含む区間で照合し、サーブ試行はクリップ内の全区間で一対一に照合しました。旧予測の再採点では80→86/94件、修正後の推定では85/94件でした。
- `f39aa5b67` 返球の根拠を残し、サーブ結果とそれに依存する判定を保留しました。observed の各条件で10試行・9点候補、oracle clip 条件で7試行・5点候補が確定から保留に変わりました。
- `726fe7520` 固定fixtureを実際の V6 CLI に通し、評価用ファイルを開く時点と、参照・人手IDを差し替えても推定入力と出力が一致することを検証しました。

全69クリップの3条件を最終HEADで再実行し、計時を除いて更新した記録と一致しました。主条件の勝者側は36/36件正解、得点後の正解包含は11/69点、停止1回・再開0回でした。 [評価記録](https://github.com/Motoki0705/tennis-lab/blob/a8156d989cbc95e7fcd3d3e324ed3a01ff12ffba/knowledge/runs/run-meiji-v6-annotated-sequence/README.md)

関連239件、PostgreSQL結合3件、規約293件（285.71秒）、ruff・mypy・knowledge検査が通過しました。CIは起動済みです。#3310 との共通化・連番調整は、#3310 のマージ後に残っています。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47014590616)

ブランチ `codex/parent-2748-issue-3279-primary`  
HEAD `a8156d989cbc95e7fcd3d3e324ed3a01ff12ffba`

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}