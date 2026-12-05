# #3536 旧OpenCV版Clip Studio画面の削除

担当issue #3536 の本文に従って削除する。合意の出典は #3524 の合意記録1。
- 削除前に `rg` で対象と3部品の参照元を確認し、本文の範囲外の利用が見つかったら削除せず `needs_parent` で返す。
- 実行キーが変わるのは合意済み（互換表を追加しない）。
- 検証: 本文の Acceptance checklist のコマンド、pre-commit、prepush。ready PRを作り（本文は日本語、`Closes #3536`）、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
