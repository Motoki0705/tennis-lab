# #3579 項目9の範囲判断（親）

固定 Meiji V6 の保存済み descriptor が `gvhmr_aligned_*` を持つ点は、#3491 の固定入力を残す合意に従い、項目9を狭める（#3524 合意記録8）。
- 削除する: `scene_schema_version` のない SceneResult v1 の読込・検証と、その合成v1・v1 round-trip のテスト。
- 残す: `gvhmr_aligned_*` の型・保存欄・読込・`dataset_publication.py` の該当処理。保存済み固定 V6 の読込を壊さないこと。
- v1 の削除で V6 の読込が壊れる部分が見つかったら、そこは削除せず `needs_parent` で返す。
- 既にコミットした項目11・13・8と合わせて、ready PRを作る（本文は日本語、`Closes #3579`、項目9を狭めた理由を記載）。#3524 合意記録8へのリンクを入れる。
- 検証: 固定V6の `clip_000` の型付き読込、対象回帰、analytics、pre-commit、prepush。PR番号・完全なHEAD・検証結果を報告して `done` を返す。
