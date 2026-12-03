[PR #3325](https://github.com/Motoki0705/tennis-lab/pull/3325) のmajor 4件を修正しました。レビュー時のHEADで4件とも再現し、修正後は単体119件・統合60件が成功しました。各コミットのpre-commitでRuffとmypyも通過しました。 [#3301の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3301#issuecomment-7363080399)

| 修正 | コミット | 回帰試験 |
|---|---|---|
| 先読み待機の中断を伝播し、入力とワーカーを解放 | `51f9016dc925b8b62df45b299d60c578fe81d6e2` | `test_prefetch_preserves_interruption_while_future_is_running` |
| 個別カメラのDINOで従来の実バッチ境界を維持 | `68ba0fc776f0b946b504ec7b78ce4780c222dfdd` | `test_camera_dino_splits_resize_shapes_within_fixed_frame_windows` |
| ViTPoseの書き戻し失敗後も正常クリップの実バッチと公開を維持 | `7d1343a2dc9e3b74179f67f08bdb28784f07de74` | `test_clip_write_failure_preserves_surviving_batches_and_publication` |
| 全フレーム指定のViTPoseをバッチ単位で前処理 | `84cdaee4ecf0410a50596f49f38293487393b9ce` | `test_dense_crop_batches_decode_lazily_and_match_legacy_preprocessing` |

複数クリップのViTPoseは、先行バッチの書き戻しと失敗クリップの除外を済ませてから次のバッチを組みます。この経路で短縮が残るか、`clip_037` の4カメラを2つの論理クリップに割り当て、ウォームアップ後に変更前後を交互に2組測ります。同じGPU jobで、修正後の全292フレームの実バッチ列と全配列を保存済みの基準実行と照合します。GPU再検証、push前の規約試験、PR更新とpushが残っています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203736206526335946_2026-12-03T02-09-53-473664053Z_280859_i3301-major-clip037-recheck-v1.job"]}}