# #3580 姿勢比較ページ・球補完の説明ショット・打者採点の単独CLI・Autoの旧スコアと旧接触の互換の削除

担当issue #3580 の本文に従って削除する。合意の出典は #3524 の合意記録6、根拠は #3578・#3546 の調査表。
- 削除前に `rg` とimport解析で参照元を確認し、本文の範囲外（保持と判断したまとまり、#3491 が使う analytics・固定成果物の読込）の利用が見つかったら、その部分は削除せず `needs_parent` で返す。
- 並行して #3579（SceneResult v1・gallery の旧人物成果物など）が進む。gallery・schema・clip_studio・pipeline/imports は触らない。
- knowledge の過去記録は変更しない。受入検索の例外として理由をPRに書く。共有memoryの観察が削除対象を引用していて prepush が落ちる場合は、親に返す。
- 検証: 本文の Acceptance checklist のコマンド、pre-commit、prepush。ready PRを作り（本文は日本語、`Closes #3580`）、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
