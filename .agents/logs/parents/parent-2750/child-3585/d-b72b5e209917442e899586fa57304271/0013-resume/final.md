A1 の train 3,349件の入力準備が CPU LSF 3583 で完了しました。視覚・tool call の manifest を照合し、入力9,829,209 token、監督172,329 tokenを確認しました。 [入力の SHA-256 と検証記録](https://github.com/Motoki0705/tennis-lab/issues/3585#issuecomment-7440915827)

排他 A100 に学習速度計測を投入しました。LSF 3584、run `20261205T155827Z-aa00` です。BF16・実効バッチ16で各構成を5更新し、後半3更新の秒／更新、token／秒、ピーク VRAM を比較します。結果を照合してから、採用構成の checkpoint 再開検証へ進みます。

実行 HEAD は `d6e29b4fedbaf10382e643aa48f4827f0dfdde28` です。 [PR #3596](https://github.com/Motoki0705/tennis-lab/pull/3596)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T155825Z_fb027b3555cb_i3585-m2-a1-speed-profile"]}}