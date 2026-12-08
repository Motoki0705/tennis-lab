B00の短期診断では、**法線勾配による分割・複製候補の選定が、上空Gaussianの増加に最も大きく影響しました。** 6,000更新時にこの選定を外すと、上空成分は345,632個から11,431個へ96.7%減りました。`percent_dense=0.01`だけでは65,841個、両方を変えると12,047個でした。 [比較図と測定表](https://github.com/Motoki0705/tennis-lab/blob/75b451b5d95ba26db035af75a2f4609ba3a4a03c/knowledge/runs/run-court-weather-sun-r3dg/README.md#density-diagnostic-results)

6,000更新のholdout PSNR差は公式設定比で−0.047〜+0.134 dBでした。比較した3,000・6,000更新の保存点はいずれもopacityリセット直後です。公式設定の30,000更新では学習429枚が21.85 dB、holdout 62枚が15.16 dBでした。学習時と共通評価のレンダラーは54組で生RGBとPSNRが完全一致しました。密度変更で30,000更新時の画質が改善するかは未確認です。

8ジョブの出力を検証しました。初回のSHA-256転記ミスによる失敗を含め、今回のGPU占有は0.4037時間、累計は手元1.2730時間、A100は0時間です。対象CPUテスト4件、規約テスト113件、比較図の再生成が通り、CIの起動を確認しました。Draft PRのHEADは `75b451b5d95ba26db035af75a2f4609ba3a4a03c`、診断用forkは `65ee5a2721fe85754c65dc3f1db428c96870dcc2` です。 [PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) · [診断用fork](https://github.com/Motoki0705/Relightable3DGaussian/commit/65ee5a2721fe85754c65dc3f1db428c96870dcc2)

本番の密度設定を変えて再学習するか、既存の2,000更新チェックポイントでリセット前のPSNRを先に比較するか、親の判断をお願いします。本番再学習と画像生成は保留です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}