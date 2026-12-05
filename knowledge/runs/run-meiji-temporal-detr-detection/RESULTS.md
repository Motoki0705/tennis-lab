# Meiji 4cam 時系列人物検出の比較結果

共通6 clipでは、TAQ-MOTR Mix と MeMOTR のPT16全7条件とMeMOTR TRT16が、native decoder と native track の両方で最良の単フレーム対照を全体 Recall@0.50・@0.75 で下回った。両時系列モデルの標準設定は、連続映像の適格な stage wall と CUDA event のどちらの Pareto でも単フレーム対照に劣後した。 [PT16の全条件表](pt16/comparison.csv) · [MeMOTRのbackend比較](followup/accuracy.csv) · [再計測のPareto](followup/pareto.json)

## 採点条件

同じ4カメラの24系列、6,844採点画像、26,276適格疑似BBoxを使用した。stride 1 は各系列の全表示フレーム 13,656枚を、stride 2 は既存採点列の 6,844枚を入力した。004・028の採点列は途中で位相が変わる。clipとcameraごとに状態を初期化し、lookaheadは0フレーム。採点は既存のquality maskを使用し、配置済みSMPLの疑似BBoxとの一致を測る。未注釈人物のFP、Precision/AP、標準MOT指標は算出対象外。各モデルの学習データ、backbone、画像解像度、score較正、track採用規則は異なる。 [入力・採点契約](README.md#inputs-and-decisions) · [学習データと公開資産](ASSETS.md)

公式の decoder 列に使う birth score は TAQ が 0.80、MeMOTR が 0.50。track の公式列は各モデルの lifecycle と出力フィルタを通した結果を使う。共通列は各ストリームに score ≥0.50 を適用する。Co-DINO の公式出力は cutoffなし。decoder には detection query と tracking query の両方を含めた。標準 stride 1 の detection query だけの Recall@0.50 は公式・共通の順に TAQ 0.26%・0.66%、MeMOTR 0.10%・0.10% だった。query別、clip・camera・選手別、matched IoU の分布は、ハッシュ付きの各条件の `accuracy.json` に保存した。 [採点と各出力の SHA-256](pt16/pt16-evidence.json)

保存済み全 query を使った追試では、Recall@0.50 は TAQ 98.26%、MeMOTR 43.47%。TAQでは箱がある参照の低scoreが主な欠測要因で、MeMOTRでは箱の位置とscoreの両方に差があった。媒体・reset・時刻・公式前処理の照合では評価配線の不整合は見つからなかった。 [低 Recall の確認と24系列の結果](RECALL_AUDIT.md)

| 標準 stride 1 と Co-DINO 対照 | 出力 | 公式 R50 / R75 / 小人物 R50 (%) | score ≥0.50 R50 / R75 / 小人物 R50 (%) |
| --- | --- | ---: | ---: |
| Co-DINO Swin-L | 単フレーム | 99.04 / 49.00 / 98.78 | 97.51 / 47.80 / 96.31 |
| Co-DINO ViT-L | 単フレーム | 99.14 / 49.93 / 98.96 | 97.71 / 48.72 / 96.49 |
| TAQ-MOTR Mix | decoder | 74.89 / 17.10 / 84.38 | 75.96 / 17.46 / 85.66 |
| TAQ-MOTR Mix | native track | 75.56 / 17.26 / 85.64 | 75.56 / 17.26 / 85.64 |
| MeMOTR PT16 | decoder | 21.08 / 7.59 / 19.50 | 21.08 / 7.59 / 19.50 |
| MeMOTR PT16 | native track | 21.08 / 7.59 / 19.50 | 21.08 / 7.59 / 19.50 |
| MeMOTR TRT16 | decoder | 21.11 / 7.54 / 19.51 | 21.11 / 7.54 / 19.51 |
| MeMOTR TRT16 | native track | 21.11 / 7.54 / 19.51 | 21.11 / 7.54 / 19.51 |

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

## MeMOTR TRT16 の全件比較

FP32 transformer・memory update のengineで13,656連続フレームを推論し、6,844画像・26,276参照を再採点した。公式閾値と共通閾値、decoderと観測されたnative trackで全体Recallは一致し、R50は5,546/26,276、R75は1,981/26,276だった。PT16に比べ、それぞれ7件増と14件減。matched IoUの中央値は0.7082、R50での欠測率は78.89%。 [同一母集団の採点表](followup/accuracy.csv)

| 比較対象 | 閾値 | 全体 R50 差 [95%区間] (pp) | 全体 R75 差 [95%区間] (pp) |
| --- | --- | ---: | ---: |
| 最良単フレーム（Co-DINO ViT-L PT16） | 公式 | −78.04 [−83.58, −72.03]・劣後 | −42.39 [−47.21, −37.58]・劣後 |
| 最良単フレーム（Co-DINO ViT-L PT16） | 共通 | −76.60 [−82.18, −70.56]・劣後 | −41.18 [−46.02, −36.38]・劣後 |
| MeMOTR PT16標準 | 公式・共通 | +0.027 [−0.023, +0.092]・同等 | −0.053 [−0.111, −0.008]・劣後 |

公式・共通ともdecoderとnative trackで同じ判定だった。単フレーム対照には全11層・両IoUで劣後。共通R50の差は小人物 −76.98 pp、交差 −52.50 pp、遮蔽候補 −29.73 pp、高速運動 −68.44 pp。PT16との全体R75差は小さいが、95%区間の上限が0未満なので事前の判定順で劣後となる。小人物R50はPT16と同等、交差R50は +0.67 pp [0.00, +1.67] で保留。 [層別の対照選択とpaired cluster bootstrap全結果](followup/bootstrap.json)

## 欠測・交差・ID

| 標準条件、共通 score ≥0.50 | 完結／左／右打切り欠測run | 完結run P95 採点点数／初回欠測からhitまで (秒) | 遮蔽復帰 打切り／60、完結 P95 (秒) | 交差 独立box／521 | 統合候補ありの交差点／重複対応 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Co-DINO ViT-L | 131 / 6 / 9 | 12.0 / 0.400 | 1 / 60、0.177 | 333 | 139 / 0 |
| TAQ decoder | 209 / 17 / 34 | 29.6 / 0.988 | 15 / 60、0.254 | 220 | 44 / 87 |
| TAQ native track | 178 / 31 / 35 | 15.2 / 0.506 | 17 / 60、0.197 | 220 | 36 / 84 |
| MeMOTR PT16 decoder・native track | 332 / 112 / 95 | 26.6 / 0.888 | 39 / 60、3.170 | 24 | 340 / 7 |
| MeMOTR TRT16 decoder・native track | 334 / 112 / 95 | 25.8 / 0.861 | 39 / 60、3.170 | 25 | 346 / 7 |

公式出力での独立boxは、Co-DINO ViT-L 497/521、TAQ decoder 157/521、TAQ native track 220/521、MeMOTR両出力 24/521。完結欠測runの復帰P95は順に0.234、0.485、0.506、0.888秒。Co-DINO ViT-Lの重複対応は公式出力で4,729、共通閾値で0だった。 [公式出力と共通閾値の時間診断](pt16/comparison.csv)

欠測runと復帰遅延は適格な採点点で算出し、採点区間の端で打ち切った。遮蔽復帰のP95には完結例を使い、各条件の打切り数を併記した。全条件で native frame ごとの欠測長と物理的な再出現からの遅延は N/A。BBox 残差は疑似BBoxの時間変化を差し引いた。Co-DINO ViT-L と TAQ decoder 両方が対応した 19,440 遷移で、中心残差 P95 は Co-DINO 0.030、TAQ 0.032（疑似BBox高単位）。MeMOTR と Co-DINO の共通 5,136 遷移では Co-DINO 0.027、MeMOTR 0.057。幅・高さの対数比残差と両者共通の分母も保存した。 [PT16の時間診断](pt16/comparison.csv) · [MeMOTRの時間・ID診断](followup/accuracy.csv) · [共通遷移での残差](pt16/bootstrap-score-ge-0.50.json)

### 標準経路とのカメラ内ID比較

[#2363 の保存済み成果物](../run-i2363-trt-player-video/README.md)から、同じ24系列の全13,656元フレームに対する DINO Swin-L TRT16、ViTPose-H、CLIP-ReID、StrongSORT++／AFLink／GSI の出力を使った。映像の実ファイルSHA、検出・特徴・追跡の96 artifact ID、その依存関係、検出・追跡で読んだ配列のSHAを照合した。検出から pose・外観特徴を付けた全画面の追跡を、コート内選手の選別前に取り出した。 [モデル設定と系列別ハッシュ](followup/standard-track-identity.json) · [再採点手順](README.md#archived-standard-tracking-comparison)

| 条件 | スコア条件 | ID switch／連続対応遷移 | 断片化／ID付き対応間隔 | ID付き対応点 | ID一貫性 |
| --- | --- | ---: | ---: | ---: | ---: |
| DINO Swin-L TRT16 ＋ 標準追跡 | 保存条件（検出閾値0.30） | 49 / 24,968 | 187 / 25,155 | 25,278 | 90.07% |
| DINO Swin-L TRT16 ＋ 標準追跡 | score ≥0.50 | 30 / 24,666 | 228 / 24,894 | 25,017 | 90.32% |
| TAQ-MOTR Mix PT16 | 公式・共通 | 15 / 19,580 | 178 / 19,758 | 19,855 | 99.25% |
| MeMOTR PT16 | 公式・共通 | 3 / 5,150 | 332 / 5,482 | 5,539 | 90.74% |
| MeMOTR TRT16 | 公式・共通 | 3 / 5,155 | 334 / 5,489 | 5,546 | 90.93% |

全条件で同じ疑似BBox・quality mask上の IoU ≥0.50 の対応を使う。ID一貫性は clip・camera・選手ごとに最頻のIDが付いた対応点の割合を対応点数で重み付けした値。対応済みの点と遷移を分母に使い、未ラベルの人物はFPに数えない。標準経路は生の検出行に戻れる観測だけを採点し、共通閾値は追跡後に元検出スコアへ適用した。AFLinkのoffline連結後のIDを使い、GSI補間は採点から除いた。native track の全8条件でも、当該フレームの decoder に由来する観測だけを採点した。 [標準経路の集計と選手別内訳](followup/standard-track-identity.json) · [PT16のID診断](pt16/comparison.csv) · [TRT16のID診断](followup/accuracy.csv)

共通閾値では、TAQの対応上のID一貫性は標準経路より8.93 pp高かった。TAQのID付き対応点は標準経路より5,162点少なく、両者で対応した観測の範囲が異なる。交差の独立boxは標準経路195/521、TAQ 220/521、MeMOTR TRT16 25/521だった。標準経路は保存時の出力を使うと274/521となる。標準経路の全体R50/R75は保存時96.20/46.88%、共通閾値95.21/46.52%。この比較には検出器の違いとAFLinkがclip全体を参照する条件差がある。 [ID・独立box・Recallの集計](followup/standard-track-identity.json)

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

RTX 5060 Tiを `--resource all` で予約し、13条件を正順と逆順で各1巡した。各試行は共通の3連続区間で90 warm-upと300定常フレーム。計測境界は前処理から同期完了までで、時系列モデルではhostのID管理とlifecycleも含む。CUDA eventはlearned frame・memoryまたはTRT engineを計測する。

新基準（定常区間の外部CPU負荷中央値 ≤2論理コア）では21/26試行・12/13条件が適格だった。旧基準では24試行が負荷あり、2試行はGPUプロセス一覧を取得できず判定不能で、適格0件だった。preflightの待ちは計23分50秒。Co-DINO ViT-Lは正順のpreflightがquiet、逆順が5分でtimeoutし、実測中の外部CPU使用量は順に中央値/P95が3.71/8.01と3.50/7.78コアだった。両巡のwallは共有負荷下の参考値。 [新旧両基準・負荷・各巡の値](followup/timing-passes.csv)

| 条件 | 新／旧適格試行数 | Stage wall P50 / P95 (ms/frame) | CUDA event P50 / P95 (ms/frame) | NVML peak増分 (GiB) | 初回のwall P50・参考 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DINO Swin-L PT16 | 2/2・0/2 | 175.14 / 199.43 | 151.90 / 172.15 | 2.352 | 206.91 |
| DINO Swin-L TRT16 | 2/2・0/2 | 116.69 / 136.69 | 75.33 / 76.11 | 0.972 | 125.78 |
| RF-DETR-L PT16 | 1/2・0/2 | 45.85 / 65.29 | 24.52 / 36.48 | 0.359 | 65.78 |
| RF-DETR-L TRT16 | 2/2・0/2 | 26.34 / 35.23 | 4.30 / 11.10 | 0.139 | 39.48 |
| ECDet-L O365 PT16 | 2/2・0/2 | 58.04 / 80.18 | 31.55 / 52.44 | 0.318 | 90.27 |
| ECDet-X O365 PT16 | 2/2・0/2 | 65.24 / 92.04 | 36.72 / 61.84 | 0.422 | 83.13 |
| RT-DETRv4-L PT16 | 2/2・0/2 | 59.54 / 74.53 | 34.51 / 48.41 | 0.330 | 76.69 |
| RT-DETRv4-X PT16 | 2/2・0/2 | 65.02 / 87.59 | 40.26 / 60.81 | 0.557 | 102.50 |
| Co-DINO Swin-L PT16 | 2/2・0/2 | 621.46 / 694.63 | 553.57 / 565.90 | 4.561 | 672.37 |
| Co-DINO ViT-L PT16 | 0/2・0/2 | 1,217.96 / 1,314.69（共有負荷下） | 1,152.68 / 1,230.51 | 10.047 | 1,331.64 |
| TAQ-MOTR Mix PT16 | 2/2・0/2 | 87.38 / 114.86 | 60.95 / 82.17 | 0.783 | 138.37 |
| MeMOTR PT16 | 1/2・0/2 | 95.09 / 112.74 | 82.87 / 100.25 | 0.873 | 136.64 |
| MeMOTR TRT16 | 1/2・0/2 | 68.69 / 75.51 | 48.10 / 50.25 | 0.535 | — |
| TAQ-MOTR Mix TRT16 | — | TRT16 parity 不合格（2回の修正後も IoU P05 0.975） | — | — | — |

全測定条件のlookaheadは0。NVMLは両試行の短区間で観測した最大増分。stage wallは適格な試行の定常フレームを、CUDA eventは両試行の定常フレームをプールした。初回値は負荷があった同一動画測定の参照列。固定96画像の速度は引き続きPT16比較表の別列にある。 [条件別の精度・速度・VRAM・試行 receipt](followup/pareto.json) · [初回結果](pt16/pareto.json)

正順から逆順へのP50変化は、ECDet-X O365 PT16でwall +14.47%、CUDA event +21.28%と最大だった（wall 59.71→68.34 ms/frame）。両巡とも新基準を満たし、外部CPU負荷中央値は1.85→1.08コア。他の条件のP50変化はwallで絶対値6%未満、CUDA eventで9%未満。絶対値10%以上のP95変化は、stage wallではECDet-L +12.29%とRT-DETRv4-X −10.61%、CUDA eventではECDet-L +19.72%、ECDet-X +10.30%、RT-DETRv4-L −13.83%、RT-DETRv4-X −14.38%。順序、GPU状態、CPUによる起動タイミングの影響はこの測定では切り分けていない。 [各巡のP50・P95と差](followup/timing-passes.csv)

長系列028/cam3の1,288フレームは、TAQ PT16で106.65〜121.30秒、MeMOTR PT16で128.18〜134.10秒、MeMOTR TRT16で78.31〜80.32秒。モデル初期化は順に5.01〜12.82、7.14〜9.35、12.49〜14.07秒。reset開始から最初の出力は120.14〜135.93、139.88〜170.38、112.43〜118.80 ms。30フレーム目以降のNVML増分は全てサンプリング上0 bytesだった。 [各巡の長系列とメモリ](followup/pareto.json)

### 精度と速度の Pareto

| 速度軸 | 同時に評価した精度軸 | Joint frontier |
| --- | --- | --- |
| 適格な stage wall のP50 | 全体 R50・R75、小人物 R50 | RF-DETR-L TRT16、RF-DETR-L PT16、ECDet-X O365 PT16、DINO Swin-L TRT16、DINO Swin-L PT16、Co-DINO Swin-L PT16 |
| 両試行の CUDA event のP50 | 全体 R50・R75、小人物 R50 | 上記6条件とCo-DINO ViT-L PT16 |

TAQ PT16およびMeMOTR PT16・TRT16の標準設定は両frontierの外にある。RF-DETR-L TRT16は新基準のwall P50が26.34 ms/frameで、3つのRecallも全て上回った。MeMOTRのTRT16化でstage wall P50は95.09から68.69 ms/frame、CUDA event P50は82.87から48.10 ms/frameに下がった。stage wallはbackend間で適格になった巡が異なる。 [3指標別のfrontierとVRAM](followup/pareto.json) · [比較図](followup/paired-repeat-frontiers.png)

## Overlay と下流評価

004/cam3 の source frame 270–294 と028/cam3 の629–653を、疑似BBox・Co-DINO ViT-L・TAQ PT16・MeMOTR PT16およびTRT16のdecoder／native trackの8面で比較した。各25連続フレーム、H.264、1920×2160、1/4速。中心282・641では、Co-DINOは手前右の選手を検出し、3つの時系列設定は共通閾値を満たすBBoxを出していなかった。単フレーム予測が保存されていない採点外フレームは画面内に表示した。 [004のreceipt](followup/overlay-004-cam3.json) · [028のreceipt](followup/overlay-028-cam3.json) · [動画の保存先とSHA-256](followup/evidence.json)

保存済み TAQ PT16 を 028/cam3（1,288フレーム）と004/cam3（586フレーム）で接続した。decoder BBoxを標準trackerに渡す経路と native IDを渡す経路が、いずれも既存の保存契約、コート上の選手選別、選別後のCOCO17観測出力を通過した。選別グループ数は標準／decoder／nativeの順に028で4／2／2、004で5／1／1。 [1視点の入出力と選別結果](TENNIS_SCENE.md#代表1視点の接続結果)

標準経路との4面overlayを別に作成した。交差の2人への独立box対応は 028 の13採点点で標準3点、TAQ両経路8点。004は標準2点、TAQ両経路0点だった。028の f641ではTAQが交差の2人を保持し、手前2人が欠測した。004の f282では標準のboxが交差の2人を囲み、TAQは両者が欠測した。カメラ間対応・3D置換の効果は未検証。 [接続のreceipt・全フレームのID・overlayハッシュ](followup/scene-connection.json)

## 未測定条件と再現

- TAQ は TRT16 parity 不合格（2回の修正後も IoU P05 0.975）。MeMOTR は FP32 transformer を使った最終試行で61フレームの parity に合格した。全件採点・速度再計測は完了した。 [構築・parity の証拠](TRT16.md#precision-only-trial-2)
- Co-DINO TRT16 は「parity不合格・診断点」。DINOv3 7B は「RTX 5060 Ti では実行不能（VRAM超過）」。 [#2702 の結果](../../nodes/player_detection/000012-run-meiji-codetr-dinov3-detection.md)
- ARUDet、MotionDETR は「公開資産なし・未実測」。 [調査した公開先と確認日](ASSETS.md)

TRT16全件と速度再計測は `bc1ca04bbf7678d91fee76ef695f2eb3ed1d2da7`。全件の raw・track・sidecarをSHA-256で照合し、PT16とTRT16の固定参照への採点をCPUで再現した。 [再計測の実行証拠](followup/evidence.json) · [再現手順](README.md#repeat-evidence-reproduction)

初回PT16のGPU実行は `6227a0b9a5e9028a3792fa9acfd458b8aa106893`、CPU再採点と動画生成は `e8ed73318e3850ca9ac7e7d8d76ab8d77ef1d493`。精度7 job と速度1 job が完了した。CPU再採点は全条件の予測・sidecarを再読込して archive hash と採点結果を照合した。予測、実行ログ、公式重み、映像は元の outputs と共有 queue に保管し、集計・出典・ハッシュを登録した。 [実行手順](README.md#full-pt16-comparison) · [予測・receipt・ログの SHA-256](pt16/pt16-evidence.json) · [集計と動画の SHA-256](pt16/record.json)
