W1の候補12段の計測結果を [draft PR #3194](https://github.com/Motoki0705/tennis-lab/pull/3194) に反映しました。ブランチは `codex/parent-2710-issue-2710-weather`、HEADは `7b7d91ca1f79c2ddfd41e4dd6458f55356b998df` です。

- 32視点の幾何QAで雨・霧とも6段中5段が合格しました。合格段は交点88点をすべて再検出し、変位p95は最大0.055 px（長辺512換算）でした。最強段は雨が5/88点、霧が88/88点の欠測で不合格でした。
- 合格10段の各512枚、計5,120枚の編集IDとSHA-256を照合しました。候補の計測と先行描画は **0.5615 GPU時間**、初回smokeの0.0306 GPU時間を含むW1累計は **0.6108 GPU時間** です。GPU総使用量の最大はQAで1,442 MiB、先行描画で442 MiBでした。 [段別の表と図](https://github.com/Motoki0705/tennis-lab/blob/7b7d91ca1f79c2ddfd41e4dd6458f55356b998df/knowledge/runs/run-court-weather-sun-weatheredit/README.md#32視点qaと先行キャッシュの実測) · [段別のSHAと実測値](https://github.com/Motoki0705/tennis-lab/blob/7b7d91ca1f79c2ddfd41e4dd6458f55356b998df/knowledge/runs/run-court-weather-sun-weatheredit/shared-grid-evidence.json)
- 検証HEADで集計値と図2枚を再現しました。W1・W2の対象CPUテスト15件、push前の規約テスト113件、pre-commitが通りました。PRのCIは実行中です。 [WeatherEditの固定fork `abacf5e885f0e2bb61b885a3be3b8ca83ca8bb8a`](https://github.com/Motoki0705/WeatherEdit/commit/abacf5e885f0e2bb61b885a3be3b8ca83ca8bb8a)

次は、同じ校正視点・両コートのROI・共有proxyで測ったW2本番の分布を受けて、親が雨・霧の弱・中を指定する段階です。先行描画は完了しており、合格段から選べる場合は追加GPU時間0で編集1,024枚を組み立てられます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}