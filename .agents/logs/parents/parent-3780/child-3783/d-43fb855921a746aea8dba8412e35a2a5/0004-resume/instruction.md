# 親からの再開指示（#3783、待機していた独立ジョブ4本の結果）

前回のターンは最終報告まで完了していましたが、実行基盤側で異常終了扱いになり、待機していたジョブの結果が自動では渡りませんでした。親が4本の結果を確認したので渡します。4本とも失敗です。原因を特定して直し、同じ4種類の検証を新しいheadでやり直してください。

## ジョブの結果

1. `20261207T180733Z_b437496e93b3_annotation-prepush-recheck`: 失敗（1 failed, 424 passed）。
   - `tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit` が不合格。指摘は `src.tennis_scene.human_annotation.point_outcome_review.__init__` で、`utils.configuration.paths.NonHydraPathBoundary.validate` に関するものです。
2. `20261207T180733Z_b10c366f6542_annotation-web-recheck`: 失敗（比較器が終了コード1）。
   - 統計は補正後の差分0、主要14表はすべて行の過不足0です。
   - `player_position_samples.input_sha256` が補正後も1,580行すべて不一致です。基準は `b22127a9…`、今回は `25a275ab…` で、`compare_web.py` に固定した対応先 `eb0e2c77…` と違います。
   - 前回のheadから今回のheadまでの間に、位置推定の入力ハッシュを構成するどの入力が変わったかを特定してください。ハッシュの対応表を書き換えるだけの修正は受け入れません。ハッシュを構成する入力を列挙し、変わったものと、バイト一致のまま残ったものを記録に示してください。意図しない入力の変化であれば実装を直してください。
   - 比較器の後段にある専用PostgreSQLのpytestは、比較器の失敗で実行されていません。
3. `20261207T180733Z_61f6ca05072a_annotation-record-repro`: 失敗。
   - `compare_events.py` の `compare_clip` で `EventDetectionConfig("annotation", match_directory=layout.root)` が `ValueError: annotation method requires a resolved match_directory` を出しました。`clip_009` までの件数出力の後、代表クリップの照合で止まっています。
   - この後の `kg_validate` と `kg_repro_paths` は実行されていません。
4. `20261207T180733Z_f3e01bd94e71_annotation-affected-tests`: 失敗（14 failed, 1209 passed, 1 error）。
   - `tests/unit/tennis_scene/analytics/point_outcome/sequence/test_evaluate_confirmation.py` の14件: `run_evaluation() got an unexpected keyword argument 'terminal_reference'` が13件、`KeyError: 'terminal_reference'` が1件。
   - `tests/unit/tennis_scene/analytics/test_outcome_gt_store.py` が収集時に `ImportError: cannot import name '_release_lineage' from 'src.tennis_scene.analytics.db.outcome_gt'`。
   - テストと実装のどちらが合意後の仕様に合っているかを確かめてから直してください。テストを通すためだけに検査を弱めないでください。

## 進め方

- 修正後、push前検査、Web用DBの照合（後段のpytestまで）、記録の再現（`kg_validate` と `kg_repro_paths` まで）、関連pytestを新しいheadで再実行し、4本とも合格を確認してから実装PRと記録専用PRを作成してください。
- 記録専用PRの本文は1行目に `Refs #3783, #<実装PR番号>` を書いてください。
- 範囲は前回の指示のままです。既存データの変更・移動・削除はしません。公開される文面に個人名・ペア名・ホームディレクトリの絶対パスを書きません。
