**現行Cを維持します。** valで選んだこの判定を、固定testの外部2D参照も支持しました。記録PRはmain向けに作成済みです。 [PR #2897](https://github.com/Motoki0705/tennis-lab/pull/2897) · [両参照の全結果と再現手順](https://github.com/Motoki0705/tennis-lab/blob/8d5cb0a3cc83b6f6278c0d3d4b7df68e1c56f04a/knowledge/runs/run-meiji-ball-selector-comparison/README.md)

外部2D参照の `observed` 集計です。F1は4 / **10** / 20 px、LOCOはfailure / coverageの順で、単位は%です。

| 条件 | val F1 | test F1 | val LOCO | test LOCO |
| --- | ---: | ---: | ---: | ---: |
| R | 19.35 / **53.67** / 63.28 | 19.37 / **52.80** / 62.43 | 72.87 / 43.44 | 76.11 / 39.94 |
| C | 29.33 / **59.33** / 63.81 | 30.59 / **58.97** / 63.00 | 71.22 / 44.89 | 74.25 / 41.60 |
| W1 | 27.64 / **56.24** / 60.68 | 28.48 / **56.28** / 60.28 | 74.22 / 41.06 | 76.02 / 39.54 |
| W8 | 27.72 / **56.19** / 60.69 | 28.50 / **56.31** / 60.38 | 74.26 / 41.14 | 75.99 / 39.59 |
| G1 | 29.39 / **58.34** / 62.16 | 30.15 / **57.83** / 61.40 | 73.08 / 42.04 | 76.58 / 38.65 |
| G8 | 29.43 / **58.46** / 62.34 | 30.24 / **58.12** / 61.68 | 72.93 / 42.33 | 76.30 / 39.04 |
| G8-cont | 29.54 / **58.41** / 62.30 | 30.22 / **58.04** / 61.62 | 72.99 / 42.21 | 76.38 / 38.92 |

- **候補数と時間モデル**。固定testでK=8の閾値後候補上限はK=1比＋0.19ポイント。G8はW8より10 px F1が1.81ポイント高いものの、LOCO failureの差は95%区間が0を含みました。方向転換遷移によるG8のLOCO failure改善は0.08ポイントでした。
- **採否**。testのC→G8は外部参照でF1 −0.85ポイント、LOCO failure ＋2.05ポイント（95%区間 ＋1.44〜＋2.88）。AI目視ではF1 ＋0.22、failure ＋1.81ポイントで、両区間が0を含みました。回復、接触近傍、誤回復、長欠測の比較動画4本を確認済みです。 [動画と照合記録](https://github.com/Motoki0705/tennis-lab/blob/8d5cb0a3cc83b6f6278c0d3d4b7df68e1c56f04a/knowledge/runs/run-meiji-ball-selector-comparison/tables/review-manifest.json)
- **条件付き追加**。Mは見送りました。多視点が支持した低順位候補は外部参照で45点、固定AI目視で0点でした。Ilinは短欠測に限る別途比較の候補です。raw誤位置からの短欠測は外部参照で367点、AI目視で5点ありました。Ilearnは独立したtrain参照の不足で保留です。

valでイベント窓の劣化を抑え、10 px F1・LOCO coverage・failureを合わせてW `wide`、G `loose` を選びました。選択を `223683e058e0ce275a5711032f23e8ca957b154d` に08:20:33 UTCで固定し、08:20:58 UTCから11クリップ・7条件のtestを一括で1回実行しました。

branch `codex/parent-2741-issue-2833-primary` の最終HEADは `8d5cb0a3cc83b6f6278c0d3d4b7df68e1c56f04a`。pytestは26件通過し、再生成した集計21ファイルは保存版とバイト一致しました。 [Knowledge library CIは実行中](https://github.com/Motoki0705/tennis-lab/actions/runs/46244032371)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}