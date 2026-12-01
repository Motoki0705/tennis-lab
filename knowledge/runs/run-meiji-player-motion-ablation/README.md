# 明治4カメラの人物heading平滑化とSMPL欠落補完

V6は向きの現行処理A0を使い、E4・E5の欠落補完は不採用とした。E5は事前登録した数値条件をすべて満たした。実データでのmesh可用率の増分は+0.176ポイントで、補完53 frameのうち現行mesh gate相当を通ったのは1 frameだった。人間はこの実測を踏まえ、2026-12-01にV6への導入を見送った。標準生成・可視化・統計・学習は現行のSceneResultを使う。[人間の方針](https://github.com/Motoki0705/tennis-lab/issues/2743#issuecomment-7303330909) · [合意変更](https://github.com/Motoki0705/tennis-lab/issues/2743#issuecomment-7307205780)

mainの比較CLIはE0・E1・E2・E4・E5を提供する。標準pipelineとV6ビルダーのキャッシュキーを保つため、実験commit `dc1e2454fec9629a00b2222a51b51e19ec576d6c` のE6公開を記録PRでrevertし、差分をknowledgeに限定した。E6はこのcommitを含む固定test時点の `4004ac4acaf086a8511c62695fb6c29200720387` で再現する。[再現手順](repro.md) · [ソース照合](run.json)

## 構成と採点

明治4カメラ `multiview-v5` のD0固定分割47／11／11のうち、validationとtestを各11 clip評価した。D0に入力選定・欠落原因・人工破損窓・既定Blender表示の診断を記録している。[D0の記録](../run-i2743-player-motion-d0/README.md) · [評価manifest](../run-i2743-player-motion-d0/evaluation-manifest.json)

| 構成 | 向き | 欠落補完 |
|---|---|---|
| E0 | A0。保存済みの身体配置 | C0。補完なし |
| E1 | A1。One Euro。最小cutoff 2 Hz、beta 0.7、微分cutoff 1 Hz | C0 |
| E2 | A2。中心時間窓0.15秒、強度1×10⁻⁶ s⁴、Huber 20°、6反復 | C0 |
| E3 | B1。観測に裏付けのない向きの急変の判定・修正。評価対象外 | C0 |
| E4 | A0 | C1。root線形、回転SLERP |
| E5 | A0 | C2。root局所GP、回転SLERP。片側3 frame、二乗指数kernel 0.08秒、context noise比0.01、線形bridgeと同じ端点 |
| E6 | A2 | C2。headingを処理してから欠落を補完 |

欠落長の上限は `round(0.20 × fps)` frame。2×2はE0・E2・E5・E6。E3はvalidationで「急変前に参照と一致し、その後参照に反して135°以上の差が持続」に該当する例が0件だったため、事前登録で省略した。testのE0でも0件だった。B1は今回の実装範囲から外し、次回改善候補 `I-2743-discovery-4ab6ac04184a3344` に記録した。下書きの子issue #3118 は `not_planned` で閉じた。[事前登録](https://github.com/Motoki0705/tennis-lab/issues/2743#issuecomment-7272594129) · [改善候補の記録](https://github.com/Motoki0705/tennis-lab/issues/2804#issuecomment-7307172040) · [#3118](https://github.com/Motoki0705/tennis-lab/issues/3118)

採点には `heading_score_mask` で選んだ強い幾何参照を使い、左右交換の疑いがある行を除外した。元clip・raw player ID・元frame・timestamp・body segment IDで結合した。mask対象はvalidation 28,483／36,380、test 23,784／30,120 player-frame。全構成の共通headingは28,468／23,693 frame、共通ターンは54／34件。testの共通2D採点点は1,929,426点。E0との差はペア付きbootstrapを10,000回実行し、区間の両端は2.5／97.5分位点とした。単位はclip、同一frameの棄却候補との比較だけは補完区間。seedは人工破損2743、bootstrap 2855。[validation集計](turn3-validation-summary.json) · [test集計](turn6-test-summary.json)

## 事前登録と評価結果

事前登録は2026-11-30T08:11:31Z。testの参照22配列を08:16:53.203Zに固定し、比較CLIを08:16:53.259Zに起動した。validationの採否規則でA0とE5を選定し、testではその選定に規則を適用した。非劣性はペア差の95%区間上限で判定し、向きの主指標の改善は区間上限が0未満のときとした。[事前登録の保存記録](turn6-preregistration.json) · [固定設定・閾値](validation-record-draft.json) · [実行記録](run.json)

heading中央値・P95、固定点再投影P95、ターンのピーク時刻差P95、振幅比P10の許容増分（振幅比は低下幅）は順に0.5°・1°・1 px・1 native frame・0.10。ターン欠測、新たな逆向きターン、共通点欠測はいずれも増分0件。向きの主指標は135°以上の差があるframe数とheading P95。補完は誤ID・退出・区間境界・禁止ケースの違反0件、補完外の変更0 frameとし、可用率増分の区間下限が0より大きく、同一frameの胴体最大残差・固定点P95の差の区間上限が各+1 px以内であることを要求した。人工全状態欠落6・12 frameで、E5のroot P95はE4比で各10%以上低減し、境界速度変化P95の増分の上限は0.10 m/s。全件の値・95%区間・閾値・合否を保存した。[条件別の判定表](turn6-adoption-conditions.csv)

| 構成 | heading中央値・P95 ° | 固定点再投影P95 px | ターン絶対ピーク差P95 ms | 振幅比P10 | mesh可用率 % |
|---|---:|---:|---:|---:|---:|
| E0 | 4.581・17.288 → 4.628・18.390 | 11.746 → 11.269 | 200.2 → 161.8 | 0.583 → 0.452 | 98.068 → 96.952 |
| E1 | 5.044・18.741 → 4.833・20.193 | 11.910 → 11.490 | 172.7 → 183.5 | 0.583 → 0.456 | 98.068 → 96.952 |
| E2 | 4.583・17.267 → 4.632・18.472 | 11.752 → 11.270 | 178.5 → 189.4 | 0.582 → 0.456 | 98.068 → 96.952 |
| E4 | 4.581・17.288 → 4.628・18.390 | 11.746 → 11.269 | 200.2 → 161.8 | 0.583 → 0.452 | 98.304 → 97.128 |
| E5 | 4.581・17.288 → 4.628・18.390 | 11.746 → 11.269 | 200.2 → 161.8 | 0.583 → 0.452 | 98.304 → 97.128 |
| E6 | 4.583・17.267 → 4.632・18.472 | 11.752 → 11.270 | 178.5 → 189.4 | 0.582 → 0.456 | 98.304 → 97.128 |

表の矢印はvalidation → test。headingとターン絶対ピーク差は共通frame・イベントをプールした。採否のheading・固定点再投影・ピーク差はclip内分位点のペア付き差。2×2の交互作用 `E6 − E2 − E5 + E0` は両splitの共通heading P95・固定点再投影P95・mesh可用率で各0［0, 0］だった。[比較表](turn6-comparison.csv) · [clip別の内訳](turn6-clip-comparison.csv)

### 向き

E1はvalidationのheading中央値・P95、testのheading P95・ターンのピーク差・振幅比で非劣性条件を超えた。E1のtest heading P95差は+1.382°［+0.614, +2.162］。E2はvalidationの非劣性条件を満たし、主指標の改善は確認できなかった。testではE2・E6のピーク差が+0.663［+0.200, +1.188］native frameで許容上限を超えた。clip 028 P2のf808–826では参照ピークとの絶対差が1→11 frameだった。E2の135°以上の差はvalidation −1 frame［−6, +3］、test +3 frame［0, +8］で、testの増分は048 P1の1 frameと064 P4の2 frameに生じた。[判定表](turn6-adoption-conditions.csv) · [clip別の内訳](turn6-clip-comparison.csv)

E2はtestの静止・緩動作のjerk P95を2243→194 rad/s³、人工90°スパイクの残差P95を90.0→5.02°に下げた。人工180°反転の残差P95は179.98°だった。D0の急変はvalidation 12件、test 7件。testでE2は4件で変化を時間方向に広げ、終点がE0と近かった。角加速度・jerk・人工スパイクの副指標を保存した。[validation集計](turn3-validation-summary.json) · [test集計](turn6-test-summary.json)

### 欠落補完

| 条件 | validationのE5差［95%区間］ | testのE5差［95%区間］ |
|---|---:|---:|
| mesh可用率（pp） | +0.236［+0.115, +0.407］ | +0.176［+0.024, +0.349］ |
| 棄却候補との胴体最大残差（px） | −0.066［−0.124, +0.041］ | +0.064［−0.001, +0.110］ |
| 棄却候補との固定点P95（px） | −0.045［−0.163, +0.018］ | +0.236［−0.028, +0.473］ |
| 人工全状態欠落6 frameのroot P95改善率 | 72.01%［70.68%, 73.31%］ | 70.75%［69.40%, 72.21%］ |
| 人工全状態欠落12 frameのroot P95改善率 | 80.45%［79.15%, 81.60%］ | 80.20%［79.29%, 81.21%］ |
| 人工6 frameの境界速度変化P95（m/s） | −0.505［−0.546, −0.462］ | −0.483［−0.539, −0.423］ |
| 人工12 frameの境界速度変化P95（m/s） | −0.785［−0.864, −0.700］ | −0.801［−0.872, −0.720］ |

人工欠落の差はE5とE4の比較。自然欠落の禁止条件、共通採点点の欠測増分、補完外の変更、出所 `interpolated` の欠落は両splitで各0件。testではE4・E5の補完は各15区間・53 frameで、共通heading・再投影・ターン指標のE0との差は各0［0, 0］だった。E5の53 frameのうち、同一frameの対照は52 frame・14区間。残る1 frameは関節支持不足で棄却候補がなく、E5補完体の胴体最大残差は17.26 px（064 P2 f1149）で、testで唯一のgate通過例だった。048・064に46/53 frameが集中し、064 P1 f441の固定点P95は棄却候補から+6.26 px増えた。validationのE4・E5・E6のgate通過はそれぞれ5・5・9/86、testは1・1・6/53だった。[補完の詳細](turn6-test-summary.json) · [clip別の内訳](turn6-clip-comparison.csv)

| 構成 | 追加未来参照の計測最大（秒、validationとtestで同値） | 事前登録上限（秒） |
|---|---:|---:|
| E0 | 0 | — |
| E1 | 0 | 0 |
| E2 | 0.066733 | 0.067 |
| E4 | 0.200200 | 0.201 |
| E5 | 0.250250 | 0.251 |
| E6 | 0.266933 | 0.268 |

自然欠落に限ったE5の最大はvalidation 0.133467秒、test 0.150150秒。E5の消失区間数はvalidationで47→23、testで57→42に減った。各splitの最長消失は5.339秒と4.004秒だった。[全指標の比較](turn6-comparison.csv)

## 限界と保存

幾何参照と固定点は同じ観測・校正に依存する。独立した正解姿勢や実退出のラベルは使用していない。棄却候補との非悪化は、困難な観測に対するペア差を示す。現行mesh gate相当を通る割合は別の品質指標になる。人工破損は元の推定値への復元一致度を測るため、実データでの補完品質や回復率の証拠とは区別する。V6では #2749 のtrackingと #2742 の身体配置の改善を優先し、時系列補正の研究は後続候補とする。[人間の方針](https://github.com/Motoki0705/tennis-lab/issues/2743#issuecomment-7303330909)

validationの同期4視点・E0/E5/E6の比較動画8本と連結版を永続出力に保存した。既存動画を研究証拠として残し、採用のための動画確認は不採用決定で終了した。[動画目録](videos.md) · [再現手順](repro.md)
