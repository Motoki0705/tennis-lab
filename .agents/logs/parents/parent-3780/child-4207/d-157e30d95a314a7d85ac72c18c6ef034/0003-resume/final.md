#4193 をベースにドラフトPRを作成しました。試合パイプラインは直接起動でき、3つの推論段だけが共有GPUを予約します。 [ドラフトPR #4218](https://github.com/Motoki0705/tennis-lab/pull/4218)

HEAD `a4a624379` で規約テスト370件、回帰試験21件、キュー結合試験3件、pre-commit が通過しました。規約テストの所要は294.05秒でした。

実機 CUDA 試験3件は先行ジョブ2件の後ろで待機中です。完了後に成功、意図的な失敗の伝播、後続ジョブへの予約返却を確認します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203123084388847473_2026-12-10T04-28-35-611152526Z_847081_match-gpu-court_seeds.job","0-8203123083698784211_2026-12-10T04-28-36-301215788Z_847187_match-gpu-observations.job","0-8203123082813096384_2026-12-10T04-28-37-186903615Z_847347_match-gpu-tracked_scenes.job"]},"pr":4218,"head":"a4a6243796f5bc7b355b79b8ba332e9f19a6c74e","verification":[{"status":"passed","summary":"規約テスト370件が294.05秒で合格し、回帰試験21件、キュー結合試験3件、pre-commit にも合格"},{"status":"not_run","summary":"本番共有キューの実機CUDA試験3件はFIFO待機中で、完了記録は未確認"}]}