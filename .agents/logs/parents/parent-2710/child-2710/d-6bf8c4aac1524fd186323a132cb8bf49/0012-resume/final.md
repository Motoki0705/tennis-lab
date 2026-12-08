B00の撮影4視点のキャッシュと、校正32視点のメッシュQAを検証しました。生成ログに記録されたSHAと、キャッシュ本体・参照データのSHAは一致しました。NHTジョブは110.259秒、GPU総使用量は最大2.40 GiB、RSSは最大2.08 GiBでした。失敗分を含む累計キュー占有は **0.41296 GPU時間** です。

100反復の診断メッシュの命中率は、床66.6%、支柱候補54.8%、フェンス候補30.0%でした。ネットROIでは網の面付近7.6%、面より奥69.2%、非命中20.9%で、網の面の欠損が目立ちました。採否は親の判断に返します。 [32視点のメッシュQA](https://github.com/Motoki0705/tennis-lab/blob/5cb3b428f78c33c200199e6c0688b0ddd8024184/outputs/court_detection/campaign/weather-sun-ablation-v1/w2-smoke-results/b00-late-fixture/sds-inputs/mesh-qa.json)

CPU事前検証を通した雨の **9フレーム・720×480、3更新** を投入しました。霧は雨のVRAM計測後に進めます。結果はPR本文に追記済みです。ローカルHEAD `5cb3b428f78c33c200199e6c0688b0ddd8024184` のpush前検証は共有CPU枠待ちです。 [Draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203782675385738372_2026-12-02T13-15-24-614261627Z_1389465_i2710-w2-sds-full-rain-batch-v2.job"]}}