#4207 の実装を `e751b1192` にコミットしました。試合パイプラインを直接起動できるようにし、`court_seeds`、`observations`、`tracked_scenes` の実行時だけ共有GPUを予約します。Codex 注釈、人のレビュー待ち、分析DBと統計は予約の外で進みます。キュー待ち時間は段の期限に含めません。

#4180 と #4181 は競合なしで合流しました。回帰試験21件、キュー結合試験3件、pre-commit が通過しました。本番共有キューにも小さな CUDA 演算を3件登録し、FIFO 待機を確認しました。 [#4207 の進捗記録](https://github.com/Motoki0705/tennis-lab/issues/4207#issuecomment-7575046890)

push 前の規約テストを実行中です。結果確認後に #4193 を base にしたドラフトPRを作成し、本番共有キューの完了記録を照合します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261210T042740Z_eab8dc76a9af_i4207-prepush"]},"pr":null,"head":"e751b11927da60689a74478eed4bf363b79a80ef","verification":[{"status":"passed","summary":"試合入口とレビュー・分析の回帰試験21件、隔離した実キューワーカーでの結合試験3件、pre-commit に合格"},{"status":"passed","summary":"本番共有キューに実機CUDA試験3件を登録し、FIFO待機を確認"},{"status":"not_run","summary":"本番共有キューでのCUDA演算と完了記録の確認は待機中"}]}