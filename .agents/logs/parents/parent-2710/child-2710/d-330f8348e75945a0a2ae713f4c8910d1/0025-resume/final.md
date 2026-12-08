リセット前の2,000更新では、**画面勾配のみで上空Gaussianが228,776個から9,706個に減り、holdout PSNRは0.379 dB上がりました。**

| 条件 | 上空Gaussian | 学習PSNR | holdout PSNR | 公式設定との差 |
|---|---:|---:|---:|---:|
| 公式設定 | 228,776 | 16.683 dB | 15.297 dB | — |
| 画面勾配のみ | 9,706 | 16.904 dB | 15.675 dB | +0.379 dB |
| `percent_dense=0.01`のみ | 83,040 | 15.053 dB | 13.915 dB | −1.382 dB |
| 両方を変更 | 9,703 | 16.882 dB | 15.621 dB | +0.324 dB |

4件の評価を固定の学習429枚・holdout 62枚と照合し、比較図を更新しました。今回のGPU占有は0.0385時間、累計は手元1.3116時間、A100は0時間です。CPUテスト20件と規約テスト113件が通過し、CIが起動しました。PRのHEADは `f61b9c33d36bde0097ff5e1d22937e5b2d6e2269` です。 [PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) · [比較図](https://github.com/Motoki0705/tennis-lab/blob/f61b9c33d36bde0097ff5e1d22937e5b2d6e2269/knowledge/runs/run-court-weather-sun-r3dg/figures/density-diagnostic-with-pre-reset.png)

画面勾配のみの30,000更新時点の画質と直射v2は未測定です。残り24,000更新と後段の評価ジョブは準備済みで、本番投入の判断を待っています。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}