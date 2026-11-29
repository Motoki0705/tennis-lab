# multiview-v5 の統計経路を全69クリップで確認

[実装 e837e982c13add5aefe7add4f2438028d4475302](https://github.com/Motoki0705/tennis-lab/commit/e837e982c13add5aefe7add4f2438028d4475302) で、meiji_4cam の固定 split（train 47、val 11、test 11）を同じ PostgreSQL 17 の別々の match context に入れた。両モードは manifest `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7` を指定した。`metrics.json` に入力方針、セル状態、帰属件数を保存した。

| 出力 | GT | Auto |
| --- | ---: | ---: |
| イベント stream | 69 | 69 |
| 接触イベント行 | 913（V4採用外を含む） | 822 |
| 選手を帰属できた打球観測 | 321/330 | 361/425 |
| ペアおよびA/Bを帰属できた打球観測 | 302/330 | 338/425 |
| 勝者を持つポイント行 | 69/69 | 0 |
| 結果を持つサーブ試行 | 70/94 | 0 |
| 確定値 / 参考推定 / 上下限 / 算出不可 | 356 / 0 / 454 / 548 | 0 / 8 / 0 / 1252 |
| 状態 complete / partial / unavailable | 43 / 313 / 1002 | 0 / 8 / 1252 |
| ネット接触行 / ネット面通過 | 35 / 274 | 34 / 338 |

GT は確認済みスコアと V4 注釈を使用した。勝者を持つ69行のうち17行に、既存の V4 とスコアから得た終了原因があった。C1 で接続する終了原因 GT はこの集計の対象外。454件の区間を出したセルは、いずれも独立した分母が空だった。区間は結果依存で除外した単位に限る。

Auto はラベル付け前の `scene_assembly` の球と人物を読み、V3の3クラス規則を実行した。v5 の追跡が記録した検出行を、#2363 の観測ストアにある検出箱、姿勢、CLIP 特徴と照合した。最大4件の等間隔サンプリングと本番の箱重みを使い、#2775 の `match_default` で連結した。アンカーは既定の入力品質により `clip_002` を選び、276行を受理した。入力記述子のハッシュを `tracking-inputs.json` に出力する。元の v5 リリースは読み取り専用で扱い、別ディレクトリに `source=auto_link` を保存した。

Auto の試合設定には検証用として最初のサーバー A、最初の A 側を −Y と指定した。GT の開始時アンカーは +Y を A としているため、A/B名を揃えた対戦側ごとの比較はこの記録の範囲外。表の帰属件数はチームの名前を区別しない。Auto の集計は oracle のクリップ境界を記録した。ポイントとサーブ試行は `point_and_serve_inference_unavailable` で保留し、打球件数8セルを参考推定として出した。暫定の打球候補とGTの母集団は異なる。表の差は可用性の確認であり、精度評価は C5 に残す。閾値の調整は行っていない。

## 再現

実装の checkout で `DATABASE_URL` を専用の PostgreSQL 17 に設定する。所有チームをあらかじめ登録して、そのIDを `OWNER_TEAM_ID` に設定する。`DATA_ROOT` は配布物と Clip Studio が参照するデータの共通ルート、`TRACKING_ROOT` は v5 の観測に対応する #2363 の全69クリップの component store を含むデータセットルートを指定する。コードと記録が別 checkout の場合、`RUN_DIR` は記録側の run ディレクトリを指す。

```bash
bash "$RUN_DIR/repro.sh" "$DATA_ROOT" "$TRACKING_ROOT" "$OUTPUT_DIR" "$OWNER_TEAM_ID"
cmp "$OUTPUT_DIR/summary.json" "$RUN_DIR/metrics.json"
```

CLI の完全な出力と連結サイドカーは指定の出力ディレクトリに生成する。Auto の件数を比較する際は同梱の試合設定を使う。
