# #3033 続きの指示（M3 のテストの置き場所を分ける）

M1〜M3 の修正（HEAD `49d0a602`）の中身は、親が受け入れます。テストの置き場所だけ直します。

## 直すこと
- M3 のテスト `test_recorded_gap_eligibility_uses_longest_gap_at_every_strength` は、C10 の視点間の三角測量の結合テストのファイル（`test_multiview_reconstruction.py`）に入っています。劣化の条件のテストなので、専用のファイルに移します。たとえば `tests/integration/tennis_scene/ball3d/test_degradation_conditions.py` です。
- 記録の run のモジュールを読み込む `_load_run_module` と `RUNS` は、2つのファイルで使います。二重に書かずに、共通の置き場所に移します。置き場所は `tests/README.md` の方針に従います（例: 同じディレクトリの `conftest.py` の fixture、または tests の helper モジュール）。
- `test_multiview_reconstruction.py` は、C10 のテストだけに戻します。M3 のために加えた import（`json`・`NDArray`・`BallSamples`）が不要になれば外します。
- テストの中身は変えません。

## 確認
- 移した後、M3 のテストが、レビューが試した変更（最長の12フレームではなく、各条件の長さで適格性を判定する）で、引き続き失敗することを確かめます。確かめた後は元に戻し、記録のコードがバイト単位で同じことを確かめます。
- C10 の結合テストが、引き続き通ることを確かめます。
- 関連の pytest・Ruff・mypy を通してから push します。PR #3038 の本文の検証の節を更新します。先頭の `Closes #3033` は、そのまま残します。

## 規則
- GPU は使いません。
- 共有 `.venv` で `uv sync` を実行しません。
- 公開する文書に、ローカルの絶対パス・セッション ID・メールアドレスを書きません。

## 最終報告
- 新しい PR の head の SHA
- 移した先と、共通にした読み込みの置き場所
- ミューテーションの確認の結果と、テストの結果
