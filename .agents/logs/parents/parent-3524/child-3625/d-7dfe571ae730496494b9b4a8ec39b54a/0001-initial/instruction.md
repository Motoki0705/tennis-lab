# #3625 整理の最後: WASB選択・V6のID作成ビルダー・LOCO評価・球3Dの結論済み診断の削除

担当issue #3625 の本文に従って削除する。合意の出典は #3524 の合意記録9（WASB）と合意記録10、根拠は #3578 の調査表。これまでの削除PR（#3591・#3592・#3615・#3620・#3637）はすべて main にマージ済み。
- 削除前に `rg` とimport解析で参照元を確認し、本文の範囲外（#3491 が使う被覆・劣化・再三角測量とその共通部品、公開済みV6の選手IDの読込・sidecar、固定V6の保存済み球 v5 の読込、疑似注釈CLI・Reveal・選手視点・gallery・visualize_tasks）の利用が見つかったら、その部分は削除せず `needs_parent` で返す。
- WASB を外すと `ball_points` の保存形式（`track_start` など）の扱いが変わる場合は、固定V6の保存済み球 v5 を読めることを実データ（`clip_000`）で確かめる。読めなくなるなら `needs_parent` で返す。
- knowledge の過去記録は変更しない。受入検索の例外として理由をPRに書く。共有memoryの観察が削除対象を引用していて prepush が落ちる場合は、親に返す。
- 検証: 本文の Acceptance checklist、pre-commit、prepush。ready PRを作り（本文は日本語、`Closes #3625`）、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
