固定mainとの新規生成比較で、`event_detection` のartifact IDとscene sidecarにバイト差が残ったため、[PR #3385](https://github.com/Motoki0705/tennis-lab/pull/3385) へのpushは保留です。検証HEADは `334a5ae2947da69a44800f5bf840329a575d982e` です。

差は、既存処理が生成時のGit HEADを記録する `ball_events.provenance.code_commit` に限られました。指定の計時値2種を正規化した後、固定mainと現HEADの全39 execution key、全配列、scene NPZ本体は一致しました。現HEAD内の1／4ワーカー比較は標準・多視点とも2本すべて一致しました。固定mainの完成マーカーもバイト一致で再利用され、39ノードすべてが `cached` でした。 [実行記録・計測値](https://github.com/Motoki0705/tennis-lab/issues/3300#issuecomment-7372265138)

| Major | 修正コミット | 主な回帰試験 |
|---|---|---|
| 1 キャッシュ互換 | `cf3945930d6697d1d55b27b15c17d77383bc752d` | `test_video_batch_reuses_pre_worker_completion_marker_and_components` |
| 2 中断時の回収 | `4fffcdffbfcbcdfa8485ff97bc993a27af82fdd2` | `test_interrupt_reaps_running_worker_and_discards_private_files` |
| 3 export・通知の再開 | `4fffcdffbfcbcdfa8485ff97bc993a27af82fdd2` | `test_cancelled_export_can_be_retried_in_the_same_executor` |
| 4 大量の計測イベント | `4fffcdffbfcbcdfa8485ff97bc993a27af82fdd2` | `test_large_cpu_recording_preserves_export_and_parent_checkpoints` |

中断・GPUエラー・fail-fastの3ケース、規約試験286件、Ruff・mypyは通過しました。GPU枠の実占有は49.22分でした。

親には、異なるHEAD間の比較に限り、生成元の来歴である `code_commit` の差を許容してpushへ進めてよいか、判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}