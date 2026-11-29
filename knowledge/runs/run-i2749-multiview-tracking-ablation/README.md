# Meiji 4cam クリップ内追跡のアブレーション

固定したMeiji 4camの候補に重複区間の再割当を適用し、devと凍結testで正しい4人の実測が揃う時刻が増えた。選手枠の核を固定した再割当 T2 を本番既定に採用した。課題と合意は [#2749](https://github.com/Motoki0705/tennis-lab/issues/2749)。

## 固定入力

`multiview-v5` の manifest SHA-256 は `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7`。SHA256SUMS の SHA-256 は `d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b`。bundle が固定する69クリップの映像と、Scene 入力記述子が参照する #2444 の候補および #2363 の検出・pose を使用した。元の成果物は読取専用で開き、参照 ID と記述子 SHA-256、配列のチェックサムを検証した。再実行は別の出力先に保存した。

時間ブロックは dev が `007, 013, 018, 029`、test が `044, 049, 056, 061`。候補の過不足・2視点支持・曖昧さの頻度から、通常区間と混雑・欠測の多い区間を選んだ。全4台で元フレームの重複は0。ブロック間には20,650フレーム以上の間隔がある。 `014` は既知例の診断に使用する。

元の観測ストアに対応する `person_appearance_features` v4 が276/276カメラ分存在した。検出記述子・カメラとフレーム・元検出行・CLIP-ReID checkpoint と crop 設定が一致した。3D候補の支持行1,144,875件の全てに正規化された有効特徴があった。固定入力の動画SHAを照合した。保存された v4 にフレーム単位の画素ハッシュは含まれていない。

## 独立した候補注釈

4台の元動画の人物cropと保存された2D関節を目視した。相互最良の2D対応で隣接する観測を連結し、時刻を分散した元検出行のcropから人物を確認した。確認した先頭・末尾の間は同じ2D区間の行を参照した。未ラベルの重複検出には、同時刻・同カメラで既に判定した行とのbboxと共通胴体関節の一致を使った。注釈生成には評価先の3D追跡IDや外観埋め込みを入力せず、同一フレームの元候補と全支持行を元資料に戻って追える。33本で2,296区間・6,462 cropを目視し、計6,887時刻の全候補にラベルまたは判定不能を付けた。 [目視した単位と画像digest](visual_reviews.json) · [GT概要とファイルdigest](annotation_summary.json)

全支持行が同じ選手と確認できた候補を正解とした。複数の人物や選手と背景が同じ候補を支持すると混入とした。支持行を特定できなかった場合は判定不能とし、候補と支持行を残した。代表8本は全5,232時刻を対象とし、そのうち5,199時刻で4人の2D存在を確認した。残り33時刻は `clip_044` で、プレー参加者からの下限評価の分母に含め、2Dで4人を確認した分母も併記した。 `clip_014` は代表8本と分け、4視点の射影と骨格を直接照合した既知ケースを含む。

対応はclip全体で一度だけ1対1に合わせた。HOTA、AssA、DetA、IDF1、IDSW、Fragは、原候補が正解人物に対応するという二値の類似度を使った。混入・非選手・判定不能は同一人物へのマッチに使わない。 `possible_four_coverage` は未確定の支持行が既知の支持行と矛盾しない場合を数える上限。検出行の判定不能を把握できるように `annotation_unknown_rate` を保存した。 [HOTAの定義](https://doi.org/10.1007/s11263-020-01375-2) · [TrackEval](https://github.com/JonathonLuiten/TrackEval)

## 2×2比較

短窓追跡と核は全条件で共通。T2とT3は各clipで部分断片、排他仮説、辺、利得を同じdigestに固定した。CLIP-ReIDは各カメラにつき時刻を分散した最大12 crop、間隔0.10秒、2Dの品質による重み付き平均を使った。devの0.4秒区間を1.5秒以内で組み合わせ、同じ側の選手だけを較正に使った。同一カメラは正3,993対・負3,964対、異カメラは正11,919対・負11,897対。ロジスティックLLRを両条件で別に求めた。重み0.10、0.25、0.40のdev T3で確認した4人充足率とIDF1は同じで、0.10を凍結した。GPUでの特徴抽出は0回。

| データ | 条件 | 正しい4人の実測 | 実測4枠 | IDF1 | HOTA | AssA | DetA | IDSW / Frag |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | T0 / T1 | 1,457/2,246 | 1,708 | .93138 | .88072 | .88996 | .87158 | 0 / 53 |
| dev | T2 / T3 | 1,919/2,246 | 2,239 | .96231 | .93152 | .93571 | .92735 | 0 / 55 |
| test | T0 / T1 | 2,187/2,986 | 2,422 | .95430 | .92146 | .93043 | .91259 | 0 / 34 |
| test | T2 / T3 | 2,676/2,986 | 2,916 | .97556 | .95445 | .95662 | .95230 | 0 / 35 |

testで4人の2D存在を確認した2,953時刻に絞るとT0→T2は2,187→2,676時刻。4人分の正しい候補があった2,677時刻では2,187→2,676時刻。T0が正解だった時刻の損失はdev・testとも0件。testの誤人物・混入率は0.149%→0.160%、保留率は4.722%→0.586%、同じ人物の2枠採用は確認値0件。 `clip_056` のf224の候補1506とf225の1512では、cam2がA、残る3台がBを支持していた。どちらもT2で採用し、混入として採点した。

testで全測定を残す場合のprecisionとcoverageは97.79%・95.28%→97.84%・99.41%。曖昧フラグ付きの測定を除くと97.99%・94.21%→98.06%・98.25%。clip別の欠測長P95と最大値、誤人物率、保留、辺や変数の数、solverの状態とgap、cache読込秒は [集計CSV](factorial.csv) と [clip別結果・実行digest](factorial.json)。

固定入力の読込を含むCPU時間のP50/P95はdevのT0が1.43/3.61秒、T2が1.45/3.67秒、testのT0が5.17/8.81秒、T2が5.16/8.89秒。各4本をまとめて計測したプロセスのpeak RSSはdevが1,383,240 KiB、testが1,282,996 KiB。T2のMILP呼出はdevが5回（margin 3回）、testが4回（margin 2回）。枠固定で解が定まる条件にはMILPを呼ばない。1グラフ5秒の上限内で全比較の最適性を証明できた。

dev T3に残った欠測は、確認できた人物・時刻で候補不足29件、時間分断4件、判定不能309件。別人が混入した時間trackletやanchor conflict、誤った核固定は確認できなかったため、SとCは見送った。外観で採用観測は変わらず、確認した混入には上流の元2D対応が関わっていたため、Pも見送った。判定不能の309件を含む他条件での有効性は未確認。T2を凍結して8本のうち未使用だったtest 4本を一度評価した。採用構成からOを外すleave-one-outはT0に一致し、testの正しい4人が489時刻、IDF1が0.02127下がった。

| 一次資料 | 本比較に対応する要素と適用限界 |
| --- | --- |
| [CLIP-ReID](https://arxiv.org/abs/2211.13977) | 既存の凍結済み1280次元を断片間の費用に利用した。論文の学習と別目的の精度値は実験に含めない。 |
| [GTA](https://openaccess.thecvf.com/content/ACCV2024W/MLCSA2024/html/Sun_GTA_Global_Tracklet_Association_for_Multi-Object_Tracking_in_Sports_ACCVW_2024_paper.html) | 外観での単眼tracklet分割は追加候補S。実施したOは元観測の時刻重複で分割する。 |
| [KPR](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/10180.pdf) | 2Dキーポイントで対象を指定する部位別外観。比較する場合は同じKPRのcropと重みでprompt有無を評価する。 |
| [LMGP](https://arxiv.org/abs/2111.11892) | 単眼trackletを使う長距離グラフの候補。観測表現と長距離辺を変えるため固定候補の初回比較から外した。 |
| [4D Association](https://openaccess.thecvf.com/content_CVPR_2020/html/Zhang_4D_Association_Graph_for_Realtime_Multi-Person_Motion_Capture_Using_Multiple_CVPR_2020_paper.html) | 元2D関節とPAFを使う共同割当の候補。既存の人単位候補だけでは棄却された対応の全てを復元できない。 |

## 診断

5秒のMILP制限を設定したT0を全69本に再実行し、保存済み追跡の配列フィールドと選別が一致した。実測で4枠が揃うのは43,726/46,228時刻、補間込みでは43,966時刻。実測未達2,502時刻のうち領域内候補が両側2つ以上あるのは2,203時刻、片側2つ未満は299時刻だった。

実測未達だった31本・2,502時刻を目視注釈と照合した。人物・時刻ごとに原因を記録し、複数人が欠けた時刻の主要因には、表の上から最初に確定した原因を数えた。選別前から異なるIDに分かれていた例は時間分断に数える。

| 主要因 | 時刻 | 判定根拠 |
| --- | ---: | --- |
| `no_valid_candidate` | 211 | 2Dで選手を確認し、当時刻にその選手を純粋に支持できる3D候補がない |
| `duplicate_skeleton` | 0 | 同じ選手を支持した候補が同時刻の2枠に入っている |
| `intra_track_id_mix` | 59 | 同じ選別IDが別の時刻に異なる選手と対応し、同時刻に欠けた人物の有効候補がある |
| `selection_excluded` | 88 | 有効候補を含む滞在閾値以上のトラックを元追跡の4枠に採用していない |
| `temporal_disconnect` | 2,031 | 有効候補はあるがその人物の枠へ時間接続できていない |
| 判定不能 | 113 | 2Dの人物存在や候補の支持行の対応が確定していない |

`clip_022` はf522でも4視点を照合した。候補3644のCは選別ID 20に割り当てられ、欠測末尾f318ではCの候補2185が別ID 1に分断されていた。 `clip_062` では、選別ID 0がf0とf107でAを支持し、後半の確認済み時刻にBを支持した。対象時刻の根拠とclip別の集計は [欠測の原因記録](missing_causes.json)。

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

### 代表3本の現行GVHMR

変更された追跡成果物から代表cameraとcropを組み直し、body_view_selection、HMR2、GVHMR、body_placement、scene_assemblyをT0・T2それぞれ新しいストアで実行した。各統合結果をv5のボール配列5種と照合した。

| Clip | 4人のGVHMR T0 → T2 | 配置済みメッシュ4人 T0 → T2 | 根移動距離P95 T0 → T2 |
| --- | ---: | ---: | ---: |
| `clip_013` | 98 → 234 /469 | 195 → 453 /469 | 0.03016 → 0.03022 m |
| `clip_014` | 127 → 231 /463 | 253 → 460 /463 | 0.05035 → 0.05167 m |
| `clip_029` | 365 → 496 /990 | 726 → 988 /990 | 0.05872 → 0.05797 m |

`clip_013` の根位置欠測は274→3選手・時刻、heading有効だがmesh無効は両条件13件。 `clip_014` の根位置欠測は210→3、`clip_029` は264→2。 `clip_029` の関節数不足による配置棄却は両条件2件。Sceneと成果物のdigest、処理別時間、棄却の全内訳は [身体下流の比較](body_comparison.json)。

追加2本を処理したGPUジョブは各条件を書き出した後、実行中の `repro.sh` 更新がシェルの読込に干渉して終了コード2になった。修正後の `--verify-existing` で6条件の書出し、身体成果物の配列、推論計測の `complete`、元のv5入力を別プロセスで照合した。推論の実行状態と読戻し結果のSHA-256は上記の身体下流記録に残した。

## 再現

`bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh baseline` で固定入力の照合と T0 の再実行を行う。アーカイブの場所は `MEIJI_V5_CANDIDATES`、`MEIJI_V5_OBSERVATIONS`、`MEIJI_V5_TRACKS` で指定できる。結果は `outputs/i2749_multiview_tracking/` へ保存する。

```bash
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh cache-audit
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh annotation --include-missing
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh review-atlas --clip clip_013 --limit 25
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh review-atlas --all-packets --skip-existing --limit 36
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh candidate-gt
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh review --clip clip_022 --frames 522
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh review --clip clip_062 --frames 0 107
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh missing-causes
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh review --clip clip_014 --frames 0 250 254 255 256 300 462
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh replay-diagnostic
bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh score-diagnostic
```

`downstream` は共有 GPU キューから実行する。診断のジョブは `0-8204078709720824037_2026-11-29T03-01-30-279175962Z_1866513_i2749-clip014-gvhmr-t0-t2.job`。追跡設定の効果は `diagnostic/replay/replay.json`、採点は `diagnostic/score/scores.json`、身体下流は `diagnostic/downstream/downstream.json` に残る。

dev/testの再現は `ablation-dev`、`freeze`、`ablation-test` の順。記録したtestのコードは `a436c22eaec2740d19d409da2af7826baff800bf`。 `freeze` はdev設定とGTのdigestを保存し、`ablation-test` は凍結したコードとGTを検査する。再現には空の `MEIJI_I2749_OUTPUT` を指定する。

`downstream-dev --clip clip_013 --clip clip_029` を共有GPUキューで実行する。両モードとも `--verify-existing` で書出しをCPUで照合する。同期比較は `render-dev --clip clip_013 --poster-frame 336` と `render-dev --clip clip_029 --poster-frame 843` で生成する。

`render-diagnostic` で4視点と同時刻の SMPL を並べた比較を生成する。 `diagnostic/comparison/clip_014_T0_T2.mp4` は原フレーム0から462まで3フレーム刻みの155枚、20,000/1,001 fps。SHA-256 は `83cf684d5a4bd5f218d1c72ac5bfe2bfb6793c47630ad8e1b1e845b1af622c3b`。入力の記述子・符号化コマンドは同じ場所の `video.json` に保存した。

3本の比較動画は原タイムラインの3フレーム刻みで、`ffprobe` で枚数155・157・330とフレームレートを確認した。 [clip_013のf336](clip_013_f336.png) · [clip_029のf843](clip_029_f843.png) · [動画のパス・digest・生成コマンド](comparison_videos.json)

## 正式レビュー後の固定条件照合

各方向の有効な支持視点の最大再投影残差を使い、矛盾する支持視点がある場合は重複仮説を未確定にした。保存済みのT2と再実行を比較すると、重複としていた7候補対が未確定になった。残差も含め15本のグラフ識別子が変わった。全69本で選手割当と全 `PoseTracks` 配列のSHA-256は一致した。4枠実測は45,878/46,228時刻、補間込みでは46,169時刻で一致した。診断・dev・testの各clipで、確認した注釈による全評価指標と曖昧除外集計も一致した。この照合には凍結済みの入力と設定を使った。

実装digestと来歴を含む記述子SHA-256は69本すべてで更新された。両方式の配列、clip別の指標、記述子のdigestを [照合結果](reassignment_review.json) に記録した。代表3本の身体比較は表に記録した追跡成果物から再計算した測定である。修正後の追跡配列は一致し、今回の照合では身体推論を再実行していない。

`bash knowledge/runs/run-i2749-multiview-tracking-ablation/repro.sh verify-repair` は既存の `structural`、`diagnostic/replay`、`dev`、`test` と注釈を読み、`review_round1` に修正版を保存する。入力の元動画、Descriptorと配列のchecksumを照合する。
