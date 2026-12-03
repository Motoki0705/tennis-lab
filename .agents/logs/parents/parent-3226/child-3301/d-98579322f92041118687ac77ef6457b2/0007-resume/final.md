major 3を `75b28df8ae0318a1fd0c5c1dea5f99a474aee3f7` で修正しました。複数クリップでもViTPoseの次バッチを先行投入し、書き戻しに失敗したクリップの行は破棄します。正常側の結果は、#3300が本番TensorRTで確認したバッチ不変性を前提に採用します。 [#3300のGPU試験](https://github.com/Motoki0705/tennis-lab/issues/3300#issuecomment-7364254503)

`test_clip_write_failure_preserves_surviving_batches_and_publication` で、失敗行が書き戻されず、正常側が失敗なしの実行と同じ結果を公開することを確認しました。関連単体119件、統合60件、pre-commitのRuff・mypyが通過しました。

前回と同じ複数クリップ条件の性能比較と、全292フレームの実バッチ・配列照合を共有GPU queueへ登録しました。結果確認後にpush前の規約試験を実行します。 [#3301の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3301#issuecomment-7363080399)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203733946169981848_2026-12-03T02-47-33-830018151Z_712926_i3301-invariant-clip037-recheck-v2.job"]}}