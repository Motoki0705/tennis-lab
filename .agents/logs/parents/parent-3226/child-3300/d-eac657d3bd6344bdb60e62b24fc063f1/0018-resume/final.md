PR #3385 の作業ブランチに、正式レビューの major 4件の修正をコミットしました。対象HEADは `cf3945930d6697d1d55b27b15c17d77383bc752d` です。pushは実データ比較の結果確認後です。

| 指摘 | 修正コミット | 主な回帰試験 |
|---|---|---|
| 既存キャッシュと完成マーカー | `cf3945930d6697d1d55b27b15c17d77383bc752d` | `test_video_batch_reuses_pre_worker_completion_marker_and_components` |
| 中断時の子プロセス回収 | `4fffcdffbfcbcdfa8485ff97bc993a27af82fdd2` | `test_interrupt_reaps_running_worker_and_discards_private_files` |
| 破棄したexportの再開 | 同上 | `test_cancelled_export_can_be_retried_in_the_same_executor` |
| 大量の計測イベント | 同上 | `test_large_cpu_recording_preserves_export_and_parent_checkpoints` |

修正前に5件の回帰試験で想定どおりの失敗を確認しました。修正後は計測ユーティリティ23件と両コミットのRuff・mypyが通過しました。固定mainと現HEADの実ファイルから互換表16件の完全ハッシュを照合し、標準構成のPyTorch・TensorRT双方でソース識別値の一致を確認しました。

関連回帰、push前の規約試験、実データ入力準備をローカルjobに登録しました。両クリップの標準・多視点比較と、固定mainによる `clip_027` の新規生成を合わせたGPU枠の見積もりは56.6分です。60分の投入判断基準内で、45分の目安を上回る分は固定mainの新規生成によります。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T065709Z_e9b9907b6dce_i3300-review-regressions","20261203T065709Z_4f1a8a792da1_i3300-review-prepush","20261203T065940Z_cdebe57fb68c_i3300-review-prepare-c1"]}}