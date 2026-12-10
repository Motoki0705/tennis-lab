初回の push 前規約テストは、GPU ワーカーの独立した入口が規約と設定台帳に合わず、370件中3件で失敗しました。ワーカーを既存の試合コマンドの内部モードに移し、`a4a624379` にコミットしました。 [#4207 の進捗記録](https://github.com/Motoki0705/tennis-lab/issues/4207#issuecomment-7575243183)

修正版で回帰試験21件、キュー結合試験3件、pre-commit が通過しました。結合試験では、内部モードを予約外から起動すると拒否されることも確認しました。

全規約テストを独立ジョブで再実行中です。合格後に #4193 を base にしたドラフトPRを作成し、登録済みの実機 CUDA 試験3件の完了記録を確認します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261210T043754Z_8dbcd6e24d1b_i4207-prepush-dispatch"]},"pr":null,"head":"a4a6243796f5bc7b355b79b8ba332e9f19a6c74e","verification":[{"status":"passed","summary":"修正版で試合・分析の回帰試験21件、実キューワーカーでの結合試験3件、pre-commit に合格"},{"status":"not_run","summary":"本番共有キューの実機CUDA試験3件はFIFO待機を確認済みで、完了記録は未確認"}]}