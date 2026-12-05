正式レビュー（run parent-3524-a166ed7fdfa046ab8c0fed1393bd1d13）の major 2件を採用する。修正を同じbranch・PR #3615 にpushしてほしい。

1. 旧選別成果物があると gallery 全体の生成が停止する。過去の標準pipelineは `selected_player_tracks` v2 を入力に `person_identities` v3 を保存していた。この組み合わせを採用した index では、旧選別カードを未対応と判定した後も、人物対応カードが依存の存否と stale 状態だけを見て `ground_distance_matrix()` を呼び、`payload()` が選別 v2 を拒否して `Review.build()` が `ValueError` で中断する（`visualization/review/gallery.py` L539 付近）。
   - 補助図の入力にも対応版チェックを適用し、旧入力の場合は補助図だけを「利用不可」と表示する。gallery 全体は止めない。旧版を黙って読む互換は足さない。
   - 選別 v2 + 人物対応 v3 の組み合わせを回帰テストに追加する。
2. SceneResult の保存・読込テストが球のカメラ対応の入れ替えを見逃す。更新後の v2 fixture（`tests/unit/tennis_scene/conftest.py` L40 付近）は `ball_uv` が全ゼロで、`test_archive.py` L141 付近の往復テストと Blender の結合テスト（`test_blender_export.py` L68 付近）は、`ball_uv` のカメラ順の入れ替えを検出できない。
   - 既存の v2 アーカイブテストに、カメラ別・フレーム別に異なる有効座標を戻し、保存された配列と読込後の値を確認する。fixture 書き換えで他に弱くなった検証がないかも見直す。

関連テスト、analytics、pre-commit、prepush を通してpushし、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
