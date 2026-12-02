# Meiji 4cam 時系列人物検出の PT16 結果

共通6 clipでは、TAQ-MOTR Mix と MeMOTR の PT16 全7条件が、native decoder と native track の両方で最良の単フレーム対照を全体 Recall@0.50・@0.75 で下回った。TAQ の QPN 設定を変えると共通 score ≥0.50 の decoder Recall@0.50 は 75.96% から 84.59% に改善した。この条件も最良対照の 97.71% を下回った。速度12条件は全件再測定し、外部 CPU 負荷が続いたため Pareto の適格点は0件だった。 [全条件表](pt16/comparison.csv) · [速度の診断](pt16/pareto.json)

## 採点条件

同じ4カメラの24系列、6,844採点画像、26,276適格疑似BBoxを使用した。stride 1 は各系列の全表示フレーム 13,656枚を、stride 2 は既存採点列の 6,844枚を入力した。004・028の採点列は途中で位相が変わる。clipとcameraごとに状態を初期化し、lookaheadは0フレーム。採点は既存のquality maskを使用し、配置済みSMPLの疑似BBoxとの一致を測る。未注釈人物のFP、Precision/AP、標準MOT指標は算出対象外。各モデルの学習データ、backbone、画像解像度、score較正、track採用規則は異なる。 [入力・採点契約](README.md#inputs-and-decisions) · [学習データと公開資産](ASSETS.md)

公式の decoder 列に使う birth score は TAQ が 0.80、MeMOTR が 0.50。track の公式列は各モデルの lifecycle と出力フィルタを通した結果を使う。共通列は各ストリームに score ≥0.50 を適用する。Co-DINO の公式出力は cutoffなし。decoder には detection query と tracking query の両方を含めた。標準 stride 1 の detection query だけの Recall@0.50 は公式・共通の順に TAQ 0.26%・0.66%、MeMOTR 0.10%・0.10% だった。query別、clip・camera・選手別、matched IoU の分布は、ハッシュ付きの各条件の `accuracy.json` に保存した。 [採点と各出力の SHA-256](pt16/pt16-evidence.json)

保存済み全 query を使った追試では、Recall@0.50 は TAQ 98.26%、MeMOTR 43.47%。TAQでは箱がある参照の低scoreが主な欠測要因で、MeMOTRでは箱の位置とscoreの両方に差があった。媒体・reset・時刻・公式前処理の照合では評価配線の不整合は見つからなかった。 [低 Recall の確認と24系列の結果](RECALL_AUDIT.md)

| PT16 標準 stride 1 と Co-DINO 対照 | 出力 | 公式 R50 / R75 / 小人物 R50 (%) | score ≥0.50 R50 / R75 / 小人物 R50 (%) |
| --- | --- | ---: | ---: |
| Co-DINO Swin-L | 単フレーム | 99.04 / 49.00 / 98.78 | 97.51 / 47.80 / 96.31 |
| Co-DINO ViT-L | 単フレーム | 99.14 / 49.93 / 98.96 | 97.71 / 48.72 / 96.49 |
| TAQ-MOTR Mix | decoder | 74.89 / 17.10 / 84.38 | 75.96 / 17.46 / 85.66 |
| TAQ-MOTR Mix | native track | 75.56 / 17.26 / 85.64 | 75.56 / 17.26 / 85.64 |
| MeMOTR | decoder | 21.08 / 7.59 / 19.50 | 21.08 / 7.59 / 19.50 |
| MeMOTR | native track | 21.08 / 7.59 / 19.50 | 21.08 / 7.59 / 19.50 |

既存8条件と Co-DINO 2条件から、層と IoU ごとに pooled Recall 最大の対照を固定した。clip × camera × player をペアで10,000回再標本化し、95%区間を判断 `5f3d845b62f4462cbda7d1cee9764733` の順序で判定した。公式出力では7条件の decoder・native track が、両 IoU の全体と全難例層で劣後だった。共通閾値も全体で全条件が劣後だった。難例では TAQ の一部の遮蔽・交差・重なりが保留で、優位・同等は0件だった。 [公式の区間と判定](pt16/bootstrap-official.json) · [共通閾値の区間と判定](pt16/bootstrap-score-ge-0.50.json)

| 共通 score ≥0.50 の層 | 疑似BBox数 | 標準 TAQ decoder の差 R50 / R75 (pp) | 標準 MeMOTR decoder の差 R50 / R75 (pp) |
| --- | ---: | ---: | ---: |
| 全体 | 26,276 | −21.75 / −31.26 | −76.63 / −41.12 |
| 小人物 | 13,330 | −10.83 / −31.73 | −76.98 / −37.02 |
| 重なり | 2,138 | −28.62 / −21.00 | −57.62 / −26.57 |
| 遮蔽候補 | 370 | −0.27 / −2.16 | −30.00 / −8.11 |
| 交差 | 1,042 | −28.50 / −23.51 | −53.17 / −27.06 |
| 高速運動 | 2,617 | −17.16 / −27.74 | −68.59 / −41.35 |
| 画像端 | 275 | −74.55 / −66.18 | −100.00 / −78.91 |

全体 decoder の共通閾値で、R50 の95%区間は TAQ [−30.64, −13.99] pp、MeMOTR [−82.20, −70.61] pp。R75 では TAQ [−35.95, −26.94] pp、MeMOTR [−45.96, −36.32] pp だった。TAQ 標準の遮蔽候補 R50 は [−14.21, +24.47] pp で保留。QPN −1 の遮蔽候補 R50 は +17.03 pp、95%区間 [−4.50, +33.06] pp で保留だった。 [共通閾値の区間と判定](pt16/bootstrap-score-ge-0.50.json)

## 欠測・交差・ID

| 標準条件、共通 score ≥0.50 | 完結／左／右打切り欠測run | 完結run P95 採点点数／初回欠測からhitまで (秒) | 遮蔽復帰 打切り／60、完結 P95 (秒) | 交差 独立box／521 | 統合候補ありの交差点／重複対応 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Co-DINO ViT-L | 131 / 6 / 9 | 12.0 / 0.400 | 1 / 60、0.177 | 333 | 139 / 0 |
| TAQ decoder | 209 / 17 / 34 | 29.6 / 0.988 | 15 / 60、0.254 | 220 | 44 / 87 |
| TAQ native track | 178 / 31 / 35 | 15.2 / 0.506 | 17 / 60、0.197 | 220 | 36 / 84 |
| MeMOTR decoder・native track | 332 / 112 / 95 | 26.6 / 0.888 | 39 / 60、3.170 | 24 | 340 / 7 |

公式出力での独立boxは、Co-DINO ViT-L 497/521、TAQ decoder 157/521、TAQ native track 220/521、MeMOTR両出力 24/521。完結欠測runの復帰P95は順に0.234、0.485、0.506、0.888秒。Co-DINO ViT-Lの重複対応は公式出力で4,729、共通閾値で0だった。 [公式出力と共通閾値の時間診断](pt16/comparison.csv)

欠測runと復帰遅延は適格な採点点で算出し、採点区間の端で打ち切った。遮蔽復帰のP95には完結例を使い、各条件の打切り数を併記した。全条件で native frame ごとの欠測長と物理的な再出現からの遅延は N/A。BBox 残差は疑似BBoxの時間変化を差し引いた。Co-DINO ViT-L と TAQ decoder 両方が対応した 19,440 遷移で、中心残差 P95 は Co-DINO 0.030、TAQ 0.032（疑似BBox高単位）。MeMOTR と Co-DINO の共通 5,136 遷移では Co-DINO 0.027、MeMOTR 0.057。幅・高さの対数比残差と両者共通の分母も保存した。 [全条件の時間診断](pt16/comparison.csv) · [共通遷移での残差](pt16/bootstrap-score-ge-0.50.json)

| 標準の native track | ID switch／連続対応遷移 | 断片化／ID付き対応間隔 | ID付き対応点 | ID一貫性 |
| --- | ---: | ---: | ---: | ---: |
| TAQ-MOTR Mix | 15 / 19,580 | 178 / 19,758 | 19,855 | 99.25% |
| MeMOTR | 3 / 5,150 | 332 / 5,482 | 5,539 | 90.74% |

ID一貫性の分子は clip・camera・選手ごとに最頻の native ID が付いた対応点数の合計。今回の全7条件で、出力された native track 行は当該フレームの decoder 由来だった。保持・予測・由来不明の行は観測から除く契約で採点した。ID診断は対応済みの点と遷移を分母に使う。 [ID診断と観測の内訳](pt16/comparison.csv) · [由来別の全件件数](pt16/pt16-evidence.json)

## 推論時の設定感度

| 変更 | 公式 decoder R50 / R75 (%) | 共通 decoder R50 / R75 (%) | 共通 native track R50 / R75 (%) |
| --- | ---: | ---: | ---: |
| TAQ stride 2 | 74.47 / 16.86 | 75.68 / 17.27 | 75.14 / 17.01 |
| TAQ `qpn_interact_max_state=-1` | 70.75 / 14.17 | 84.59 / 19.92 | 78.55 / 17.62 |
| MeMOTR stride 2 | 21.01 / 7.58 | 21.01 / 7.58 | 21.01 / 7.58 |
| MeMOTR `long_memory_lambda=0` | 21.24 / 7.64 | 21.24 / 7.64 | 21.24 / 7.64 |
| MeMOTR `long_memory_lambda=0.04` | 21.24 / 7.63 | 21.24 / 7.63 | 21.24 / 7.63 |

TAQ QPN −1 は標準と比べ、共通 decoder R50 が +8.63 pp [1.77, 15.98] で優位。共通 R75 は +2.46 pp [−0.37, 5.45]、公式 R50 は −4.14 pp [−12.32, 4.09]、track R50 は +2.99 pp [−4.57, 10.94] で保留。TAQ の stride 2 は全体 R50 で保留、R75 で同等だった。MeMOTR の3変更は全体 decoder・track の両 IoU で同等だった。いずれも同じ重みを使った推論設定の比較で、同条件で学習した単フレーム版との比較は未実施。 [設定感度の全区間](pt16/bootstrap-score-ge-0.50.json) · [公式条件の区間](pt16/bootstrap-official.json)

## 同一 queue job の速度とVRAM

RTX 5060 Tiを `--resource all` で予約し、12条件を1プロセスずつ切り替えた。共通の3連続区間で各30 warm-upと100定常フレームを測定した。計測境界は前処理から同期完了までで、時系列モデルは host 側の ID 管理と lifecycle 更新を含む。1論理コア以上の外部CPU使用が2回連続して観測された場合に1回再測定する事前規則を適用した。12条件×2試行の全てで外部CPU負荷が持続した。全2,136サンプルの外部負荷中央値は3.26論理コアで、記録上は `python` が最大だった。プロセス名だけでは個別jobの特定はできない。 [測定手順](README.md#same-job-speed-comparison) · [試行別のログ・receipt と負荷判定](pt16/pareto.json)

| 条件 | 定常 wall P50 / P95 (ms/frame) | NVML peak増分 (GiB) | lookahead (source frame) |
| --- | ---: | ---: | ---: |
| DINO Swin-L PT16 | 206.91 / 268.63 | 2.35 | 0 |
| DINO Swin-L TRT16 | 125.78 / 151.84 | 0.96 | 0 |
| RF-DETR-L PT16 | 65.78 / 106.05 | 0.36 | 0 |
| RF-DETR-L TRT16 | 39.48 / 78.75 | 0.14 | 0 |
| ECDet-L O365 PT16 | 90.27 / 140.71 | 0.32 | 0 |
| ECDet-X O365 PT16 | 83.13 / 132.98 | 0.42 | 0 |
| RT-DETRv4-L PT16 | 76.69 / 111.13 | 0.33 | 0 |
| RT-DETRv4-X PT16 | 102.50 / 151.33 | 0.56 | 0 |
| Co-DINO Swin-L PT16 | 672.37 / 813.61 | 4.56 | 0 |
| Co-DINO ViT-L PT16 | 1,331.64 / 1,496.92 | 10.05 | 0 |
| TAQ-MOTR Mix PT16 | 138.37 / 204.04 | 0.78 | 0 |
| MeMOTR PT16 | 136.64 / 211.78 | 0.87 | 0 |

TAQ と MeMOTR のモデル初期化は6.26秒と7.94秒。長系列 028/cam3 の reset 開始から最初の出力までは266.42 msと188.24 ms、デコード込み1,288フレーム全体は191.44秒と181.54秒。先頭30フレーム以降の NVML 増分はサンプリング上両方とも0 bytes、Torch allocated の変化は29,184 bytesと15,872 bytesだった。全件精度7条件の実測 wall は1条件20.4〜70.5分、最大プロセスRSSは2.49 GiB、保存した予測と採点の合計は3.04 GB。 [精度ジョブの実測](pt16/pt16-evidence.json) · [長系列と計測の詳細](pt16/pareto.json)

三つの Recall 指標と連続入力 P50 の Pareto は、事前の負荷基準を満たした点だけを使う。`no_eligible_pairs` のため各 frontier は空。表と図の速度は外部負荷のある診断値で、速度の優劣は保留。固定96画像の計時は全条件表の別列に保存した。比較を成立させるには、ホストのCPU負荷を抑えた時間帯に全条件を同一 queue job で再計測する。 [速度と Recall の診断図](pt16/paired-speed-recall.png) · [Pareto の出力](pt16/pareto.json)

## Overlay と下流評価

004/cam3 の source frame 270–294 と 028/cam3 の629–653を、疑似BBox・Co-DINO ViT-L・両時系列モデルの decoder と native track の6面にした。各25連続フレーム、H.264、1920×1620、1/4速。中心282と641の表示では、コート手前右の選手に Co-DINO がBBoxを出し、両時系列モデルは該当箇所にBBoxを出していなかった。単フレーム予測が保存されていない採点外フレームは画面内にその旨を表示する。映像は worktree の outputs に保存した。 [004 の receipt](pt16/overlay-004-cam3.json) · [028 の receipt](pt16/overlay-028-cam3.json) · [出力先と動画 SHA-256](pt16/record.json)

下流の候補は、同じ pose・選手選別・3D入力の下で、decoder のBBoxを既存 tracker に渡す構成と native track の camera-local ID を使う構成。標準のカメラ間対応には引き続き pose・選手選別・外観特徴が必要。#2636 の停止例への接続と3Dの検証は未実施。 [下流の入出力契約](TENNIS_SCENE.md)

## 未測定条件と再現

- TAQ は TRT16 parity 不合格（2回の修正後も IoU P05 0.975）。MeMOTR は FP32 transformer を使った最終試行で61フレームの parity に合格した。全件採点と新しい速度測定は別実行で扱う。 [構築・parity の証拠](TRT16.md#precision-only-trial-2)
- Co-DINO TRT16 は「parity不合格・診断点」。DINOv3 7B は「RTX 5060 Ti では実行不能（VRAM超過）」。 [#2702 の結果](../../nodes/player_detection/000012-run-meiji-codetr-dinov3-detection.md)
- ARUDet、MotionDETR は「公開資産なし・未実測」。 [調査した公開先と確認日](ASSETS.md)

GPU実行は `6227a0b9a5e9028a3792fa9acfd458b8aa106893`、CPU再採点と動画生成は `e8ed73318e3850ca9ac7e7d8d76ab8d77ef1d493`。精度7 job と速度1 job が完了した。CPU再採点は全条件の予測・sidecarを再読込して archive hash と採点結果を照合した。予測、実行ログ、公式重み、映像は元の outputs と共有 queue に保管し、集計・出典・ハッシュを登録した。 [実行手順](README.md#full-pt16-comparison) · [予測・receipt・ログの SHA-256](pt16/pt16-evidence.json) · [集計と動画の SHA-256](pt16/record.json)
