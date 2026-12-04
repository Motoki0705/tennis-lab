CPU 準備が完了し、GPU 計測に入れる状態です。#3388 は OPEN で、M4 思考モードの作業が残っています。GPU は未投入です。#3388 の作業完了を確認し、計測の開始順を指定してください。 [#3388 の状況](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7399769407)

- Train 3,349 件の視覚テンソルを再デコードせずに分離しました。再生成した JSON の入力 token と監督ラベルは全件で一致しました。移行・照合は 2,340.60 秒で、入力 8,687,200 token、監督 51,765 token です。固定版 FlashAttention のビルドも完了しました。 [実行証拠と SHA-256](https://github.com/Motoki0705/tennis-lab/pull/3452#issue-)
- HEAD `38022b9d39c583a2115ff92f8e03e9ab80aae66b` を draft PR #3452 に push 済みです。関連 pytest 26 件、pre-commit、push 前規約テスト 286 件が通過し、GitHub CI が起動しました。 [PR #3452](https://github.com/Motoki0705/tennis-lab/pull/3452) [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47258903566)
- 最初の計測は BF16、micro-batch 1、SDPA、全層 gradient checkpointing です。1 更新を仮に 1〜2 分とすると、20 更新を 6〜7 条件で約 2〜5 GPU 時間です。初回の実測で見積もりを更新します。本番学習は共通 `submit_contact` 描画の取り込み後です。 [#3474](https://github.com/Motoki0705/tennis-lab/issues/3474)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}