#3087 の計測を完了しました。試験スクリプト、ジョブ出力、計測コマンド、削除確認を記録しました。[#3087 の計測結果](https://github.com/Motoki0705/tennis-lab/issues/3087#issuecomment-7305139051)

- **LSF 排他**では、GPU 0 が稼働中に `Exclusive_Process` に切り替わり、両ジョブ終了後に `Default` に戻りました。`CUDA_VISIBLE_DEVICES=0` で、2本目は `ngpus_physical` の確保待ちになり、1本目の終了後に実行されました。
- **I/O** では、`[local path]` の読み出しが NFS に比べて小ファイル3,000個で約3.5〜5.8倍、2 GiBファイルで約3.9〜4.4倍速くなりました。Drive の上り・下りは、128 MiBの1ファイルで **11.04 / 13.84 MB/s**、100 KiBの128ファイルで **0.15 / 0.35 MB/s** でした。往復した129ファイルの SHA-256 はすべて一致し、サーバーと Drive の試験データの削除も確認しました。
- **大学の規則**は親で確認済みで、#3081 の運用方針に反映されています。[大学の回答要旨](https://github.com/Motoki0705/tennis-lab/issues/3087#issuecomment-7304324174)

**入力は Drive を正本とし、実行ホストのジョブ専用 `[local path]` に取得する方式を既定として提案します。** 今回の両サイズで読み出しが速く、`[local path]` が消去されても Drive から再取得できます。

**#3092 の `lsf_job.sh`** では、最初の `SIGINT` から終了処理を始め、後続の `SIGTERM` で二重実行しない設計が適しています。Bash と子プロセスは両方のシグナルを約9.01秒間隔で受信しました。`SIGKILL` は最初の受信から約18秒後と終了記録から判断しました。チェックポイントは通常運転中に Drive に保存する前提です。

作業ブランチは `codex/parent-3081-issue-3087-primary` です。リポジトリの差分、新規コミット、PR はありません。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}