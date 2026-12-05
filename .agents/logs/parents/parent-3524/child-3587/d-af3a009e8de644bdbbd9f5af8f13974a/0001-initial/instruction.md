# #3587 未分割映像の経路（unsegmented）の削除

担当issue #3587 の本文に従って削除する。合意の出典は #3524 の合意記録7、根拠は #3578 の調査表。
- 削除前に `rg` とimport解析で参照元を確認し、本文の範囲外（多視点3段・共有校正・共有side・匿名ID連結、既存Auto releaseの読込、#3491 が使う analytics・固定成果物の読込）の利用が見つかったら、その部分は削除せず `needs_parent` で返す。
- 並行して #3579（SceneResult v1・gallery 旧表示・clip_studio・pipeline/imports）と #3580（pose_comparison・Blender球補完ショット・hitter_eval CLI・analytics の旧Auto互換）が進む。それらのファイルは必要最小限しか触らず、競合しそうなら PR に明記する。
- knowledge の過去記録は変更しない。受入検索の例外として理由をPRに書く。共有memoryの観察が削除対象を引用していて prepush が落ちる場合は、親に返す。
- 検証: 本文の Acceptance checklist のコマンド、pre-commit、prepush。ready PRを作り（本文は日本語、`Closes #3587`）、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
