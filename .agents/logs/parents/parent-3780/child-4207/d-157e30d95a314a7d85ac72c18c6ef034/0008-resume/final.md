`fb2f2a94f` で、前回と同じ引数・試合出力先・統計出力先を使い、構築を独立ジョブとして再起動しました。構築と画面監視はどちらも稼働中です。 [PR #4218 の進捗](https://github.com/Motoki0705/tennis-lab/pull/4218#issuecomment-7608666392)

最初の起動補助はキューの PID ファイル確認で止まりました。公開済み目録から再開する経路に合わせてその確認を外し、試合コマンドを起動しました。起動前の28段の完了記録を控えてあるため、画面が応答したら再計算の有無と所要時間を照合します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T032314Z_9f2cdbf53ef0_i4207-review-resume-ready"]},"pr":4218,"head":"fb2f2a94f7233925d961a118399df75b8fa00d5b","verification":[{"status":"passed","summary":"前回と同一のHEAD、worktree、全引数で既存出力への独立ジョブを起動し、28段の完了記録とレビュー未保存を起動前に確認"},{"status":"not_run","summary":"再利用の照合と新しいレビューURLは画面の応答待ち"}]}