# #3543 終了したボール比較の描画と不採用のボール選択方式の削除

担当issue #3543 の本文に従って削除する。合意の出典は #3524 の合意記録2。
- 削除前に `rg` で対象の参照元を確認し、本文の範囲外（特に analytics・WASB・`evaluation/ball3d` の #3491 が使う部分）の利用が見つかったら、その部分は削除せず `needs_parent` で返す。
- knowledge の過去記録（ログ・再現スクリプト）は変更しない。受入検索の例外として理由をPRに書く。
- 検証: 本文の Acceptance checklist のコマンド、pre-commit、prepush。ready PRを作り（本文は日本語、`Closes #3543`）、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
