# Meiji 4camの幾何参照headingを検証する

multiview-v5の固定validation 11 clip、36,380 player-frameに、[参照headingの出力契約と採点規則](https://github.com/Motoki0705/tennis-lab/blob/979107b6059a9e9439f5f57a22c8552ca8633003/src/tennis_scene/evaluation/body_placement/README.md#face-signed-heading-reference)を適用した。採点maskは検証前の `08bff9311183555ade7423b68dea5984672f63fe` で固定した。入力は #2857 のS0 traceと保存済みv5の観測・カメラ・mesh。`sha256sum --strict -c SHA256SUMS` で21,412ファイルを照合し、v1とv5の人物componentの配列・実装系譜は69 clipで一致した。clip_012、015、026は参照の付け替えがあった。D0の保存表と4つの結合キーおよび2D rowを全36,380行で照合した。再計算したv1の幾何6列は元のtraceと一致した。 [検証データとSHA-256](validation.json)

## 支持と最終headingとの差

| 指標 | 主条件（鼻・両耳） | D0（両眼も使用） | #2743 D0の記録 |
| --- | ---: | ---: | ---: |
| 体幹の無向軸 | 34,514（94.87%） | 34,514（94.87%） | 34,514（94.87%） |
| 顔で前後を決定 | 31,902（87.69%） | 31,995（87.95%） | 31,995（87.95%） |
| 強い支持 | 28,483（78.29%） | 28,540（78.45%） | 28,540（78.45%） |
| 採点mask | 28,483（78.29%） | 28,540（78.45%） | — |
| 強い支持と公開v5 headingの共通行 | 28,468 | 28,525 | 28,525 |
| 同じ共通行での円周差 中央値 / P95 | 4.58° / 17.29° | 4.59° / 17.45° | 4.59° / 17.45° |
| 採点maskとCPU replayの `R_final` headingの共通行 | 28,469 | 28,526 | — |
| 同じ共通行での円周差 中央値 / P95 | 4.58° / 17.29° | 4.59° / 17.45° | — |

D0の無向軸・符号付き・強い支持はそれぞれ保存表と全行一致し、符号付き31,995行の最大角度差は0.000003°未満。主条件に対しD0は136行で符号を決定し、43行で耳と眼の符号が競合した。両条件で符号付きの31,859行は角度も一致した。主条件の符号付き参照は、支持が2視点相当120行、3視点相当2,210行、4視点相当29,572行。支持数は使った顔の共通inlier数と体幹点のinlier数の最小値で、強い支持には2視点以上とconfidence・残差等を要求する。左右交換は評価可能な118 view-pairのうち49件で疑いが出た。49行はいずれも強い支持の条件外だった。 [D0の原記録](https://github.com/Motoki0705/tennis-lab/blob/db462cb8736fed46d53509a1f5b613c1c897d8b7/knowledge/runs/run-i2743-player-motion-d0/README.md)

| 合成headingの判定不能理由 | 主条件 | D0 |
| --- | ---: | ---: |
| 体幹対の実測不足 | 592 | 592 |
| 水平幅が閾値未満 | 966 | 966 |
| 腰・肩の無向軸が不一致 | 308 | 308 |
| 顔点不足 | 4 | 4 |
| 共通の顔支持視点不足 | 1 | 0 |
| 顔の法線成分不足 | 2,607 | 2,472 |
| 耳と眼で符号が競合 | 0 | 43 |
| 合計 | 4,478 | 4,385 |

旧v1は33,376行、D0は31,995行、共通は31,742行だった。円周差のP95は約0.000001°で、0.001°を超えた517行のうち516行ではD0の0.12 mの幅条件で腰か肩の一方が外れた。残るclip_045 raw ID 1 f268は180°差だった。耳の法線方向成分の比率61.1%は旧v1の50%条件を満たす。D0の65%条件では眼が選ばれ、符号が逆になる。主条件では `FACE_INDETERMINATE` になる。支持の選択は対象行に加え、一部の行の参照角度にも影響した。 [行別照合](validation.json)

## clip_012の4視点動画

奥側のraw ID 3、body segment 1をf751–823で描画した。各視点の収録元frame、原映像、採用2D点、再投影した実測3D骨格と公開meshを同期し、腰・肩別の角度、顔confidence、支持数、幅、判定不能理由、左右交換の検査状況を表示した。H.264で73 frame、14.985 fps、4.872秒。4本の入力動画をSHA-256とPTSで照合した。動画は実装worktreeの `outputs/heading-reference/checked-validation/clip_012/clip-012-heading-reference.mp4` に保存した。 [動画のハッシュとframe別数値](clip-012-evidence.json)

| clip frame | 公開meshの正面 | 合成 / 腰 / 肩 | 支持 | 採点対象外の根拠 |
| --- | ---: | ---: | ---: | --- |
| 781 | +92.57° | −66.26° / −73.79° / −58.73° | 2視点 | 鼻の平均confidence 0.48 |
| 787 | −109.94° | −73.06° / −71.41° / −74.71° | 3視点 | ID接戦 |

f781→787の公開正面の円周差は157.49°、SO(3)相対角は157.32°、幾何参照の円周差は6.80°。近いcam2はf780–784で採用2D rowが欠け、f785で復帰した。cam3はこの区間で採用rowがなかった。両端で左右交換を検査できる視点対が0件だった。観測と推定の差がある候補として扱い、真の向きや急変の原因は未確定。幾何参照と配置は観測を共有するため、円周差は参照との整合を示す。

## 再現

人物componentの照合と動画描画は、#2829でmainに入った同じcheckoutの診断bundleを使う。検証モードはそのbundleと本記録のSHA-256を照合する。 [身体配置診断の再現部品](../run-meiji-body-placement-diagnosis/) · [診断の記録](../../nodes/tennis_scene/000113-run-meiji-body-placement-diagnosis.md)

```bash
bash knowledge/runs/run-meiji-heading-reference/repro.sh verify
```

`B` は `multiview-v1` と `multiview-v5` があるbenchmarksディレクトリ、`R` は診断の `repro.sh run` が `original-sha256.txt` と `s0-69/` を出力したディレクトリ、`D0` は #2743 の `player-frames.npz`。`RECEIPT` は `multiview-v5` をカレントディレクトリとして実行した `sha256sum --strict -c SHA256SUMS` の標準出力。`OUTPUT` には新規ディレクトリを指定する。S0の各 `stages.npz` は診断の `s0-audit.json` に記録されたSHA-256を照合してから読み込む。

既存の #2857 実測出力 `body-placement-study` を使う場合は、そのパスを `HISTORICAL_REPLAY`、新規の入力ディレクトリを `R` に設定し、上流と同じ配置を作る。元のファイルは読み取り専用で使う。

```bash
mkdir "$R"
ln -s "$(realpath "$HISTORICAL_REPLAY/s0-69")" "$R/s0-69"
ln -s "$(realpath "$HISTORICAL_REPLAY/recording-sha256.txt")" "$R/original-sha256.txt"
```

```bash
bash knowledge/runs/run-meiji-heading-reference/repro.sh \
  "$B" "$R" "$D0" ckpt/body_models "$RECEIPT" "$OUTPUT"
```

出力はclipごとの参照heading・結合キー・`R_final` を含むNPZ、全11 clipの集計JSON、代表区間の動画とframe別JSON。検証はCPUで、注釈作成、上流再推論、B/Rやsolverの条件比較は対象外。SO(3)と円周差、腰・肩別の符号、欠測理由、左右交換、列結合は合成テストでも確認した。
