W1の共通天候箱を使うTSDFと、修正後の雨・霧の小型SDSを共有キューに投入しました。Draft PR #3233の公開HEADは `78bbb2b0ef751379bc9379797dc3008bde23a2a9` です。 [Draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233)

- **TSDF**は指定どおりvoxel幅0.005 scene units（7.16 cm）を採用しました。床下の追加範囲を設けず、15,504 block、推定RSS 7.68 GiBです。429撮影視点で箱の角まで覆う深度上限を46.4 mとしました。CPUの平面fixtureで、マスク付き融合とメッシュ出力を確認しました。B00実行には10 GiBのメモリ上限と8 GiBのRSS監視を設定しています。 [2DGS fork `4fa2e12c1a3c8ea7443a4eb2478db2e495ac7438`](https://github.com/Motoki0705/2d-gaussian-splatting/commit/4fa2e12c1a3c8ea7443a4eb2478db2e495ac7438)
- **小型SDS**は雨・霧とも5フレーム、352×240、3更新で、メモリ上限は各18 GiBです。T5キャッシュの再計算照合はCPU資源待ちです。 [Let it Snow! fork `dc8a036bd11227944ae030ac4c531cefae6e1c5b`](https://github.com/Motoki0705/let-it-snow/commit/dc8a036bd11227944ae030ac4c531cefae6e1c5b)

CPUテスト18件とpre-push規約テスト113件が通過し、CIの登録を確認しました。今回分を除く累計GPU占有は0.18316時間です。メッシュとSHA、32視点のメッシュQA、本番粒子数のMPM、本番形状のSDSおよび残り費用は、投入したジョブの結果を受けて確認します。 [Knowledge library CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46827382446)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203806035752658542_2026-12-02T06-46-04-247341457Z_4170261_i2710-w2-b00-tsdf-common.job","0-8203806035216721919_2026-12-02T06-46-04-783278080Z_4170357_i2710-w2-sds-small-rain-capped-v2.job","0-8203806034821921241_2026-12-02T06-46-05-178078758Z_4170462_i2710-w2-sds-small-fog-capped-v2.job"]}}