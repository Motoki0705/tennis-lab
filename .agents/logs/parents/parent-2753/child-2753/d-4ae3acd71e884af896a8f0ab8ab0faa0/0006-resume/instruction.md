# 追加依頼（同じPR #2827 で続ける）: #2888 の再export検査への対応と main の取り込み

最終評価の報告を受け取った。正式レビューの前に、次を行ってほしい。規則版 v2 の判定ロジック・閾値と、評価結果は変えない。

1. **再exportの解消**: #2756 の PR #2888（main にマージ済み）が `tests/e2e/development/test_architecture_boundaries.py::test_tennis_scene_does_not_reexport_imported_symbols` を追加した。`src/tennis_scene/analytics/point_outcome/evidence.py:27` の `NET_PLANE_GUARD_M = DEFAULT_THRESHOLDS.net_plane_tolerance_m` は、import した値をモジュール直下で公開名に付け替えているため、他モジュールの値の別名公開として検出される。
   - `evidence.py` と `evaluation.py` の両方で `src.tennis_scene.ball_events.rules` の `DEFAULT_THRESHOLDS.net_plane_tolerance_m` を直接参照する形に直す。`evaluation.py` から非公開名を import しない。
   - ほかにも同じ形（import した名前から始まる修飾名を公開名へ代入）が #2827 の追加ファイルに無いか確かめる。
2. **main の取り込み**: origin/main（#2888 を含む）をこのブランチへ merge する。#2888 は tennis_scene 全体の再exportを削除し（例: `clip_studio/__init__.py` の export 系）、analytics からアプリ実装（`clip_studio.web`・`clip_studio.export`・`generate_dataset.pseudo_annotation`・Blender bundle・再構成の実行側）への依存と動的 import も境界検査の対象にした。#2827 のコードがこれらに当たれば、定義元からの import に直す。Alembic の head が1本であることも確かめる。
3. **結果が変わらないことの確認**: 修正と取り込みの後に、最終評価と同じコマンドを再実行する。全69点×2入力モードの各点の判定・保留理由・指標、(A)(B)×P0/P1/P2 の値が、記録PR #2904 の値と完全に一致することを確かめる（これは再現確認で、新しい評価ではない）。差が出たら直さずに報告する。
4. `tests/e2e/development/test_architecture_boundaries.py`、`tests/unit/utils/configuration`、`tests/unit/tennis_scene/analytics`、PostgreSQL 統合テストと pre-commit を通して同じPRへ push する。PR #2827 の本文の参照は `Refs #2753` のままにする（closing keyword は親が付ける）。記録PR #2904 は変更しない。

最終メッセージに、直した箇所、取り込みで直した参照、再現確認の結果（一致を確かめた対象）、新しいHEADを書き、PR CI 完了前に `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}` で終える。
