v4・v5 の `scene.npz` を manifest の SHA-256 と照合してから P 軸を読む修正を push し、既存の ready PR の本文を更新しました。ブランチは `codex/parent-2882-issue-3114-primary`、HEAD は `c55148ae86248fd37f2dfb741d5bc95f0c4c581c` です。 [PR #3139](https://github.com/Motoki0705/tennis-lab/pull/3139)

`test_legacy_selected_rejects_swapped_scene_with_same_p_axis` の v4・v5 両ケースで、同じ P 軸を持つ別アーカイブの拒否を確認しました。pre-commit、対象テスト48件、規約テスト281件が通過しました。

実装修正 `3c6bbca336480cf4ba9ef0429491c14519c5630f` で全69クリップを再実行し、GT・Auto・照合結果の7文書が前回とバイト一致しました。最終 HEAD への差分は、規約テストで検出されたテストの import 1行の修正です。 [PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46697098855)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}