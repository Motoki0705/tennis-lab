# Meiji 4cam クリップ内追跡のアブレーション

[#2749](https://github.com/Motoki0705/tennis-lab/issues/2749) の固定入力調査と `clip_014` の診断。条件選定のための dev/test 評価は進行中。

## 固定入力

`multiview-v5` の manifest SHA-256 は `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7`。SHA256SUMS の SHA-256 は `d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b`。bundle が固定する69クリップの映像と、Scene 入力記述子が参照する #2444 の候補および #2363 の検出・pose を使用した。元の成果物は読取専用で開き、参照 ID と記述子 SHA-256、配列のチェックサムを検証した。再実行は別の出力先に保存した。

時間ブロックは dev が `007, 013, 018, 029`、test が `044, 049, 056, 061`。候補の過不足・2視点支持・曖昧さの頻度から、通常区間と混雑・欠測の多い区間を選んだ。全4台で元フレームの重複は0。ブロック間には20,650フレーム以上の間隔がある。 `014` は既知例の診断に使用する。

元の観測ストアに対応する `person_appearance_features` v4 が276/276カメラ分存在した。検出記述子・カメラとフレーム・元検出行・CLIP-ReID checkpoint と crop 設定が一致した。3D候補の支持行1,144,875件の全てに正規化された有効特徴があった。固定入力の動画SHAを照合した。保存された v4 にフレーム単位の画素ハッシュは含まれていない。

## 診断

5秒の MILP 制限を設定した T0 を全69本に再実行し、保存済み追跡の配列フィールドと選別が一致した。実測で4枠が揃うのは43,726/46,228時刻、補間込みでは43,966時刻だった。実測未達2,502時刻のうち、領域内候補が両側2つ以上あるのは2,203時刻、片側2つ未満は299時刻だった。これは候補数の集計であり、人物単位の原因分類に使う4視点の照合は進行中。

`clip_014` の f254 で、候補1816（元ID 0）と候補1809（元ID 30）の支持観測は、白い帽子と淡色の上衣の同じ選手を捉えていた。T2 は候補1816を核に保持し、候補1809を選外に残した。f255の候補1817からは同じ枠へ接続した。f255の候補1823では cam0 の非選手と cam3 の選手が混在しており、採点時に正解から除いた。元の検出行を記録した [4視点の診断ラベル](clip_014_diagnostic_labels.json)。

| 診断指標 | T0 | T2 |
|---|---:|---:|
| 4枠の実測時刻 | 255/463 | 463/463 |
| 目視済み7時刻の正しい4人 | 3/7 | 7/7 |
| 同7時刻の IDF1 | 0.9231 | 1.0000 |
| GVHMR が4人揃った時刻 | 127/463 | 231/463 |
| 配置済みメッシュが4人揃った時刻 | 253/463 | 460/463 |
| 実測がある選手・時刻のうち根位置が無効 | 2/1,644 | 3/1,852 |
| 根位置の隣接フレーム移動距離 P95 | 0.0504 m | 0.0517 m |

両方の Scene で HMR2、GVHMR、身体配置、組立を別の新規ストアで実行した。v5 のボール配列5種は両条件とも一致した。再計算書出しの SHA-256 は T0 が `84cb3ae6aa87c92c105f94c878a4601f6fdaad1a643dbb6bfcb86584e8e8fb6a`、T2 が `102b10ef843ec393386ef157efc525ea465c2ba93b2529dcf4b73849882597cf`。 [f255の同期比較](clip_014_f255.png)。

## 再現

`bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh baseline` で固定入力の照合と T0 の再実行を行う。アーカイブの場所は `MEIJI_V5_CANDIDATES`、`MEIJI_V5_OBSERVATIONS`、`MEIJI_V5_TRACKS` で指定できる。結果は `outputs/i2749_multiview_tracking/` へ保存する。

```bash
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh cache-audit
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh annotation --include-missing
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh review --clip clip_014 --frames 0 250 254 255 256 300 462
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh replay-diagnostic
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh score-diagnostic
```

`downstream` は共有 GPU キューから実行する。診断のジョブは `0-8204078709720824037_2026-11-29T03-01-30-279175962Z_1866513_i2749-clip014-gvhmr-t0-t2.job`。追跡設定の効果は `diagnostic/replay/replay.json`、採点は `diagnostic/score/scores.json`、身体下流は `diagnostic/downstream/downstream.json` に残る。

`render-diagnostic` で4視点と同時刻の SMPL を並べた比較を生成する。 `diagnostic/comparison/clip_014_T0_T2.mp4` は原フレーム0から462まで3フレーム刻みの155枚、20,000/1,001 fps。SHA-256 は `83cf684d5a4bd5f218d1c72ac5bfe2bfb6793c47630ad8e1b1e845b1af622c3b`。入力の記述子・符号化コマンドは同じ場所の `video.json` に保存した。
