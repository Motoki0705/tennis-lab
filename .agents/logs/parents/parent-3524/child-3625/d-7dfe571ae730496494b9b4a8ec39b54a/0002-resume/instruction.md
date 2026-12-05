# #3625 親の判断（needs_parent への回答）

- `evaluation/ball3d/baseline.py` と `evaluation/ball3d/court.py`（とそれらが使う最小の共通部品）は**残す**。直接注釈の結合・E2Eテストの fixture と共有コートの観測検査が現行機能の検証に使っており、切り離しは整理のまとめの範囲を広げるため今回は行わない。PR本文に残した理由と、受入検索で残る参照（baseline の利用3行など）を明記する。
- それ以外のコミット済みの削除（WASB 実行経路、V6 の ID 作成CLI、LOCO、`stages`・`acceptance`・`runner`・`scoring`）はそのまま進める。
- 実行中の analytics・prepush の結果を確認し、通ったら push して ready PR を作る（本文は日本語、`Closes #3625`、#3524 の合意記録9・10 へのリンク）。PR番号・完全なHEAD・検証結果を報告して `done` を返す。
