# PT16 の低 Recall を保存済み出力で確認

同じ疑似BBoxと一対一の IoU マッチングで、標準 stride 1 の全 decoder query を再採点した。公式閾値と共通 score ≥0.50 を適用した採点は保存済み receipt と一致した。両モデルの raw には0.50未満の行が残っており、追加GPU推論の必要はなかった。 [24系列とシフト検証の内訳](recall-audit/recall-audit.json)

| 標準 PT16 | 公式 R50 | score ≥0.50 R50 | 全 query R50 / R75 | IoU ≥0.50 の箱がすべて score <0.50 の参照 | IoU ≥0.50 の箱がない参照 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TAQ-MOTR Mix | 74.89% | 75.96% | 98.26% / 35.72% | 5,861 / 26,276 | 457 / 26,276 |
| MeMOTR | 21.08% | 21.08% | 43.47% / 14.43% | 5,880 / 26,276 | 14,855 / 26,276 |

TAQ の主な R50 欠測要因は低scoreだった。全 query を許しても R75 は最良の単フレーム対照 Co-DINO ViT-L の公式49.93%に届かなかった。MeMOTR は両方の問題があり、対応候補の位置そのものが不足する参照の方が多かった。全 query の結果は位置診断として使う。部分ラベルでは閾値緩和による FP の変化を評価できない。 [共通採点の結果](RESULTS.md)

TAQ は smoke と同じ 003/cam0 で共通 R50 98.11%を再現し、公式0.80では94.73%。004/cam3 の共通 R50 は25.14%で、全 query を使うと97.76%だった。004 の cam2 と cam3 は同じ試合・同じ採点時刻で、中央値BBox高は70 pxと72 px、TAQ 共通 R50 は98.14%と25.14%。MeMOTR は057/cam0・cam1・cam3で共通 R50 が0%、cam2では23.47%。cam0 の参照BBox高中央値は83 pxで、全 query R50も24.87%だった。画角、重なり、照明、プレーヤーの位置は同時に変わるため、単一要因の効果は分離できない。 [カメラ別の分母・Recall・BBox高](recall-audit/recall-audit.json)

## 系列別 Recall@0.50

単フレーム欄は固定6 clip全体で最良のCo-DINO ViT-L PT16。数値は%で、共通閾値は全モデルで score ≥0.50。

| clip / camera | 参照数 | Co-DINO 公式 / 共通 | TAQ 公式 / 共通 / 全 query | MeMOTR 公式 / 共通 / 全 query |
| --- | ---: | ---: | ---: | ---: |
| 003/cam0 | 740 | 99.86 / 98.51 | 94.73 / 98.11 / 99.32 | 22.30 / 22.30 / 47.43 |
| 003/cam1 | 740 | 99.05 / 99.05 | 48.51 / 48.92 / 93.51 | 7.57 / 7.57 / 18.51 |
| 003/cam2 | 740 | 99.73 / 98.65 | 97.97 / 98.92 / 99.59 | 33.51 / 33.51 / 46.62 |
| 003/cam3 | 740 | 100.00 / 99.19 | 49.59 / 50.00 / 96.62 | 22.57 / 22.57 / 36.89 |
| 004/cam0 | 1,071 | 99.35 / 96.08 | 52.38 / 52.47 / 98.97 | 22.22 / 22.22 / 61.72 |
| 004/cam1 | 1,078 | 99.63 / 98.14 | 93.23 / 93.51 / 99.26 | 7.33 / 7.33 / 25.42 |
| 004/cam2 | 1,078 | 99.35 / 97.50 | 96.75 / 98.05 / 99.72 | 51.58 / 51.58 / 65.96 |
| 004/cam3 | 1,070 | 98.50 / 93.55 | 24.58 / 25.14 / 97.76 | 35.51 / 35.51 / 39.72 |
| 013/cam0 | 796 | 99.75 / 99.75 | 97.61 / 97.61 / 99.50 | 21.36 / 21.36 / 68.72 |
| 013/cam1 | 796 | 98.24 / 97.24 | 86.18 / 86.68 / 94.60 | 0.88 / 0.88 / 11.68 |
| 013/cam2 | 796 | 98.24 / 93.22 | 67.21 / 67.46 / 97.86 | 45.85 / 45.85 / 65.95 |
| 013/cam3 | 796 | 97.49 / 89.20 | 27.64 / 30.65 / 98.87 | 27.39 / 27.39 / 35.93 |
| 028/cam0 | 2,577 | 99.92 / 99.50 | 95.65 / 96.70 / 98.29 | 18.12 / 18.12 / 51.77 |
| 028/cam1 | 2,577 | 99.42 / 98.45 | 90.88 / 91.62 / 98.53 | 7.49 / 7.49 / 27.94 |
| 028/cam2 | 2,518 | 98.69 / 97.90 | 70.61 / 73.31 / 98.57 | 27.36 / 27.36 / 67.12 |
| 028/cam3 | 2,577 | 98.95 / 98.18 | 53.74 / 54.13 / 97.32 | 14.28 / 14.28 / 24.56 |
| 040/cam0 | 835 | 98.92 / 97.96 | 68.38 / 71.86 / 98.80 | 35.21 / 35.21 / 63.23 |
| 040/cam1 | 835 | 99.16 / 98.68 | 93.89 / 94.25 / 97.49 | 12.46 / 12.46 / 28.74 |
| 040/cam2 | 835 | 98.08 / 97.25 | 70.18 / 71.74 / 99.28 | 50.66 / 50.66 / 78.56 |
| 040/cam3 | 835 | 98.92 / 97.49 | 72.69 / 73.05 / 98.56 | 26.11 / 26.11 / 44.79 |
| 057/cam0 | 571 | 100.00 / 100.00 | 96.50 / 96.67 / 98.60 | 0.00 / 0.00 / 24.87 |
| 057/cam1 | 571 | 99.65 / 99.65 | 93.17 / 93.52 / 98.77 | 0.00 / 0.00 / 36.78 |
| 057/cam2 | 571 | 100.00 / 100.00 | 97.72 / 97.72 / 100.00 | 23.47 / 23.47 / 37.65 |
| 057/cam3 | 533 | 97.94 / 96.25 | 51.97 / 54.41 / 98.87 | 0.00 / 0.00 / 9.57 |

## 入力と時刻の確認

固定 manifest・source 映像の SHA-256、24系列の独立reset、順序・出力件数・lookahead 0、採点 FrameKey の一致を照合した。悪化した各モデルの系列と良好な系列で、予測時刻だけを −15、−5、−2、−1、0、+1、+2、+5、+15 source frames ずらした。全比較は端の15フレームを除いた同じ参照を使った。TAQ 004/cam3 の共通閾値は0ずれで253/1,015、最大256/1,015。MeMOTR 057/cam0 は全シフトで共通閾値0/507、全 query でも0ずれ129/507に対し最大134/507だった。両系列の落ち込みを時刻ずれで説明する根拠は得られなかった。 [シフト毎の対応数](recall-audit/recall-audit.json)

入力はフル解像度1920×1080のBGR。TAQは公式evalと同じRGB・float32 [0,1]・torchvision antialiased bilinearを使用し、実入力H×Wは768×1344。MeMOTRは公式`SeqDataset.process_image`のRGB・OpenCV bilinear・ImageNet mean/stdを使用し、実入力は800×1422。固定adapterの先行CPU公式照合は003/cam0の連続3フレームで、両モデルのBBox・scoreの最大差が0、reset replayも一致した。該当receiptのSHA-256はTAQ `0b3ae532bcf04d104e61021c66a341688910d4f0c773aea879b25754208694a7`、MeMOTR `1232e35e6dbc023ab0938e7527c254b21d5f08330ec2f5618f7f4e790c46ceaa`。この照合は既存の短区間に限る。 [固定前処理とCPU照合手順](ASSETS.md)

004/cam3のframe 282と057/cam0のframe 142を目視した。004ではCo-DINOが手前右の選手を検出し、TAQは他の人物に高scoreを出した。057では遠方の小さい選手と手前の大きい選手の両方が見える一方、MeMOTRの共通閾値のraw・trackは表示対象0件だった。057の動画はフレーム139–145の7枚で、`outputs/meiji-temporal-detr-detection/recall-audit-v1/057-cam0.mp4` に保存した。 [004のreceipt](pt16/overlay-004-cam3.json) · [057の媒体・動画SHA-256](recall-audit/057-cam0.json)

## 再現

`production` はPT16ジョブの出力ルート、`out` は [CPU再現](README.md#cpu-reproduction) の出力ルートを使う。`audit_output` は新規ディレクトリ。保存済み集計の SHA-256 は `1fa424a00693159814223c883ae8b16f9fe77a454f916ce2764a827de89e2439`。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -B "$run/recall_audit.py" \
  --cohort "$bench/multiview-player-evaluation-v1" --codino "$out/codino-stage1" \
  --input-plan "$out/inputs-stride-1.json" --production "$production" \
  --output "$audit_output/recall-audit.json"

.venv/bin/python -B "$run/render_overlay.py" \
  --cohort "$bench/multiview-player-evaluation-v1" --source "$bench/multiview-v1" \
  --artifacts "$artifacts" --codino "$out/codino-stage1" --control codino-vit-l/pt16 \
  --clip 057 --camera cam0 --center 142 --radius 3 \
  --sequence "$production/accuracy/memotr-pt16-stride1/sequence" \
  --output "$audit_output/057-cam0.mp4"
```
