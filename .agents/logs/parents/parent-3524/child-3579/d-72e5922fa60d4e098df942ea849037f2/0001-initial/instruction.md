# #3579 後方互換の削除（SceneResult v1・旧GVHMR整合欄・projects.json v1・v2ボール注釈の取込・galleryの旧人物成果物）

担当issue #3579 の本文に従って削除する。合意の出典は #3524 の合意記録5、根拠は #3546 の調査表。
- 削除前に `rg` とimport解析で参照元を確認し、本文の範囲外（特に #3491 が使う固定成果物の読込・照合、analytics、SceneResult v2〜v5）の利用が見つかったら、その部分は削除せず `needs_parent` で返す。
- 後方互換のためだけのコードは残さない方針（ユーザーの意向）。現行形式の挙動は変えない。
- knowledge の過去記録は変更しない。受入検索の例外として理由をPRに書く。共有memoryの観察が削除対象を引用していて prepush が落ちる場合は、親に返す。
- 検証: 本文の Acceptance checklist のコマンド、pre-commit、prepush。ready PRを作り（本文は日本語、`Closes #3579`）、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
