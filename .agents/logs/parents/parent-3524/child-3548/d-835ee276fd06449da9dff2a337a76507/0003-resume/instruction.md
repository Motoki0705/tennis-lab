正式レビューの major を採用する。修正を同じbranch・PR #3553 にpushしてほしい。

指摘: 削除した `tests/unit/tennis_scene/test_meiji_v6_benchmark.py` の `test_component_descriptor_and_array_consume_verified_open_content`（main 9efe659 の240行付近）は、残る `ClipStore.load` を直接検証している。チェックサム検証中に記述子と配列のパスが差し替わっても、検証した内容を読み、元の配列をFortran順のメモリマップとして返すことを確かめるケースで、既存の破損テストでは検出できない回帰。

依頼:
- このケースを `tests/unit/tennis_scene/pipeline/test_component_store.py` へ移す。meiji_v6 への依存は持ち込まず、共通ストレージの契約だけを検証する形にする。
- 削除した他のテストにも、残る共通コード（`pipeline.storage`・`schema`・`archive`・`player_identity`・LOCO読込など）を直接検証するケースがないか見直し、あれば同様に移す。
- PR本文のテスト対応表を更新する。
- 移したテストと関連テスト、pre-commit、prepush を通してpushし、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
