# #3548 player_motion_refinement・meiji_v6・身体配置評価の削除

担当issue #3548 の本文に従って削除する。合意の出典は #3524 の合意記録3、根拠は #3544 の調査コメント。
- 削除前に `rg` とimport解析で参照元を確認し、本文の範囲外（多視点3段・unsegmented・player_identity・pose_comparison・analytics・標準の身体配置）からの利用が見つかったら、その部分は削除せず `needs_parent` で返す。
- 並行して #3543（`visualization/ball3d`・ボール選択方式の削除）が進んでいる。`evaluation/README*` や `src/utils/configuration/inventory.py` で競合しうるので、変更はその節だけに留める。
- 検証: 本文の Acceptance checklist のコマンド、pre-commit、prepush。ready PRを作り（本文は日本語、`Closes #3548`）、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
