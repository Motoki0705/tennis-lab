初回のS2 fixtureは、GPU queueのサービス環境で `nvidia-smi` を解決できず、描画前に終了しました。占有は **21.4秒（0.0059 GPU時間）** です。WSLのパスを明示して同じfixtureを再登録しました。

Knowledge CIが拒否したuv lockは、内容とSHA-256を保って `.toml` として保存しました。ローカル検証は838ノードでエラー・警告0件、prepushは113件通過、19.82秒です。修正を [Draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) のHEAD `d0405bbab0d49c51ed5a8e477a1eb499cf162925` に反映しました。R3DG forkは `d4ac220d4b7fce20d617a5d82c736937e0096a68` を使用しています。

影・BRDF・checkpoint復元のGPU検証と、B00の費用・ピークVRAMの計測は再試験の結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203811981222991150_2026-12-02T05-06-58-777008849Z_2958464_i2710-r3dg-fixture-v2.job"]}}