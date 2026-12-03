[PR #3038](https://github.com/Motoki0705/tennis-lab/pull/3038) に push しました。新しい HEAD は `234db633d2f2563dfaa7096d961d1710129c0d6a` です。PR 本文に移動前後の対応と検証結果を追記し、先頭の `Closes #3033` を確認しました。[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46547389197)

- M3 を `tests/integration/tennis_scene/ball3d/test_degradation_conditions.py` に移し、`RUNS` と `_load_run_module` を `tests/support/knowledge_runs.py` で共有しました。C10 と M3 のテスト本体は移動前とバイト単位で一致しました。
- 適格性を最長12フレームから条件ごとの長さに変えると、直前・直後・ランダムの3配置すべてで M3 が失敗しました。復元した `conditions.py` は #3039 のマージ版とバイト単位で一致しました。
- 復元後は C10・M3 の結合テスト6件が通過し、関連 pytest は **117件成功（9.42秒）**。Ruff、mypy、pre-commit も通過しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}