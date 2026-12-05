#3631 の修正を、最新の #3632 を含む `3fa4f5ebfa448f342c95963203292d66550c77a9` にまとめました。予定 base は `codex/parent-3538-issue-3610-primary` です。

- 先行の V6 照合では、ペアA得点時の終点が候補64・ゾーン判定済み17・欠測47となり、API と保存値が一致しました。
- `0011 → 0012 → 0013_positioning` の単一 head と、データ入り `0012` からの更新を確認しました。回帰で失敗した2件は、位置指標の適用範囲とダウングレードの保護条件に沿ってテストを修正し、関連4件が通りました。

依存PRで S4 の版が更新されたため、最新HEADで空DBからの V6 構築・照合、対象回帰、prepush を実行中です。成功後に同じ PR の base を変更して push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T141819Z_10379ffd2c61_positioning-review1-current-v6","20261205T141820Z_d845f9b2c829_positioning-review1-current-regression","20261205T141820Z_6af0f32db552_positioning-review1-current-prepush"]}}