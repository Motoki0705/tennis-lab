`video_000` の全長チャンク書き出しを CPU ジョブとして起動し、稼働を確認しました。4台の共通撮影区間を、修正済みの整数フレーム軸で **33チャンク、116,711フレーム**に分けます。出力先は `outputs/i2992-full-chunk-ball-v1` です。

全33チャンクの境界、同期値、i935 の重みの SHA-256 を起動前に確認しました。関連単体テスト8件も通過しました。書き出し完了後、映像とフレーム軸を照合してから GPU half キューへ投入します。GPU 使用は **0秒** で、候補比較・採用・test 評価はその後に進めます。

- 実装 HEAD [`d77c27dda1d9fc59a244a57e3792d6924fe8b59a`](https://github.com/Motoki0705/tennis-lab/commit/d77c27dda1d9fc59a244a57e3792d6924fe8b59a)
- 記録 HEAD [`96402b92a3424e64caa5f8a5468805e6bb382737`](https://github.com/Motoki0705/tennis-lab/commit/96402b92a3424e64caa5f8a5468805e6bb382737)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T120627Z_dc7847988b34_i2992-full-chunk-media-v1"]}}