[PR #3458](https://github.com/Motoki0705/tennis-lab/pull/3458) のレビュー修正を `e51d79e2f40657767953cd84677e67509ed1f995` にコミットしました。

- **Major 1** — 多視点再構成と `meiji_v6` の既存のキャッシュ制約を、push後にPR本文へ記載します。
- **Major 2** — 制御送信を非ブロッキングにし、終了待ちと強制終了後の回収に上限を設けました。`test_sampler_backpressure_does_not_block_inference` と `test_stopped_sampler_shutdown_is_bounded_and_reaped` が通過しました。
- **Major 3** — Linuxの親死亡通知で採取子が終了するようにしました。`test_parent_sigkill_terminates_stopped_sampler_without_leaving_temp_files` で、停止中の子が終了し、採取用の一時ファイルが残らないことを確認しました。 [Linux man-pages](https://man7.org/linux/man-pages/man2/PR_SET_PDEATHSIG.2const.html)

関連117件とRuff・mypyのpre-commitが通過しました。修正後の計測、固定mainの `cached` 照合、push前規約試験を同じローカルジョブに登録しました。pushはその結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T190135Z_52b7b1915804_i3450-major-checks"]}}