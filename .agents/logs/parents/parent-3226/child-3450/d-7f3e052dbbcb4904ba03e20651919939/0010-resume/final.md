[PR #3458](https://github.com/Motoki0705/tennis-lab/pull/3458) に修正コミット `e51d79e2f40657767953cd84677e67509ed1f995` をpushし、本文を更新しました。PRはreadyで、現HEADのCIは実行中です。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47182689346)

- **Major 1** — `multiview_scene` と `meiji_v6` の既存のキャッシュ再生成条件を、PR本文の「残る確認事項」に記載しました。
- **Major 2** — 制御送信をノンブロッキングにし、終了待ちと子の回収に上限を設けました。`test_sampler_backpressure_does_not_block_inference` と `test_stopped_sampler_shutdown_is_bounded_and_reaped` が通過しました。
- **Major 3** — 親のSIGKILLで採取子も終了するようにしました。`test_parent_sigkill_terminates_stopped_sampler_without_leaving_temp_files` で、停止中の採取子の終了と採取用一時ファイルの消失を確認しました。

外部計時の平均は、記録なし **8.310秒**、あり **8.424秒（+1.37%）** でした。組別の最大差は+3.52%、記録の開始・終了込みの平均差は+2.44%です。記録の項目は一致し、固定mainのstoreは `cached` と判定され、成果物のバイト列も一致しました。関連120件、push前規約164件、Ruff・mypyが通過しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}