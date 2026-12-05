# #3609 後方互換4項目の削除（注釈完了票の精度省略・GVHMR旧B1 TRT・球v4/選別v2・多視点追跡の旧断片統合）

担当issue #3609 の本文に従って削除する。合意の出典は #3524 の合意記録8、根拠は #3546 の調査表。
- 削除前に `rg` とimport解析で参照元を確認する。#3491 が使う固定V6の観測・SceneResult の読込や analytics が旧版の受付に依存しているとわかったら、その部分は削除せず `needs_parent` で返す（実データ: 固定V6 `clip_000` の観測を読んで確かめる）。
- 並行して #3579（SceneResult v1・clip_studio・pipeline/imports・gallery）、#3591（pose_comparison・Blender球補完・hitter_eval・analytics 旧Auto）、#3592（unsegmented）が進む。それらのファイルは必要最小限しか触らない。
- knowledge の過去記録は変更しない。受入検索の例外として理由をPRに書く。共有memoryの観察が削除対象を引用していて prepush が落ちる場合は、親に返す。
- 検証: 本文の Acceptance checklist、pre-commit、prepush。ready PRを作り（本文は日本語、`Closes #3609`）、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
