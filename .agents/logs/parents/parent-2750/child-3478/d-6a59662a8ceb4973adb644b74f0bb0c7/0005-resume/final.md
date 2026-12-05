VPN 復旧後、M5 の非思考・自由生成64件（LSF 3528）の `DONE` と Drive 保存を確認しました。実行 HEAD は `f6a6814127a1e9078929cc149a2cf580ae279c89` です。候補順と全重みの SHA-256 が一致し、全64件が停止 ID `248046` で終了しました。厳格採点はコードフェンスによる `invalid_json` が58件、`invalid_label` が6件でした。ピーク VRAM は79,285 MiB、評価全体は1,067.58秒、LSF 使用時間は1,151秒です。由来別の指標と生出力のハッシュを記録しました。 [Draft PR #3479](https://github.com/Motoki0705/tennis-lab/pull/3479)

3528 の監視は、終了通知後に古い `RUN` 表示を読み、評価終了から14秒で `bkill` を試みました。LSF は終了済みとして拒否しました。監視を修正し、終了通知と `bjobs` が食い違う場合、期限前のタイムアウト、期限を超えた自ジョブの3ケースを模擬検証しました。

現 HEAD `3794bf5696b3bd80b5f29795b8678167f3521e12` では、Qwen4 が思考の遷移表を複製し、名前指定の文法もリクエストごとに matcher を作ることをコードで確認しました。実機での複数リクエスト検証は、CPU ジョブ3532で Podman の FUSE マウントが切れ、パーサーの読み込み中に止まりました。後始末も `[local path]` の作成に失敗したため、LSF が追跡していた3532専用の pause プロセスだけを停止しました。3532 の最終状態は `EXIT`（`TERM_RUNLIMIT`）です。現 HEAD の Python CI も annotation と runtime verifier の8件で失敗しています。 [CI の結果](https://github.com/Motoki0705/tennis-lab/actions/runs/47301685014/job/144935088149)

残り3条件の GPU 投入は保留しています。Podman の実行領域をログイン時の `[local path]` から独立させ、短い CPU 検証を1回再試行してよいか、親の判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}