# 明治4カメラの身体配置診断

人物の主入力は meiji_4cam `multiview-v5` です。公開manifest、全ファイル目録、原収録4台、SMPL-Xと補助資産のSHA-256は [input-receipt.json](input-receipt.json) に記録しました。 `SHA256SUMS` の21,412件を照合しました。v1とは69本の人物観測・カメラ・身体選択・GVHMR・配置・統合scene内の人物配列の内容ハッシュが一致します。012・015・026はボール改訂に伴い参照が変わっています。

[固定split](split.json) はv5の分割から選んだval/test各4本です。時刻と既存のボールイベント情報で先に固定しました。testの最初はvalidationの末尾より109秒以上後です。元の4台は1つの同時収録に属します。016と064は診断用です。064は公開のpinned testに含まれますが、今回のtest集計から除外しました。判定用の向きラベルと手修正2D点は作成していません。

## 保存版69本の欠測

時刻の重複は、元IDの観測 → 身体入力（代表視点の観測なし → sampling/selection） → 支持jointとyaw/scale → solver → 速度 → heading → meshの段階順で処理しました。各player-frameは最初の欠測を1つ持ちます。複数の原因が同時に生じた時刻は94件でした。[元集計](saved-coverage-summary.json)

| 最初の欠測 | 排他的な時刻 | 該当時刻 | Player-frame |
| --- | ---: | ---: | ---: |
| 元IDの実測観測なし | 2,502 | 2,502 | 2,555 |
| 身体入力なし、代表視点の観測なし | 115 | 115 | 115 |
| 身体入力なし、代表視点の観測あり | 125 | 149 | 244 |
| 配置で有効joint不足 | 22 | 24 | 24 |
| Solver失敗 | 1,006 | 1,006 | 1,006 |
| Root・heading有効、mesh再投影で棄却 | 509 | 577 | 590 |

4人mesh有効は41,949/46,228時刻、欠測は4,279時刻・4,534 player-frameです。表の排他的時刻数はユーザー診断と一致しました。clip_016のID 3で、連続支持区間f0–1005が関数評価上限に達し、区間全体が無効になりました。CPUでも同じ失敗を再現しました。失敗時のnfev/njevの実値とoptimalityは旧実装に保存されていません。[clip_016 数値診断](clip-016-metrics.json)

## CPUと保存版の照合

元の生成commitは `01421ac96bbf9472258a930d42c8688c1d546ae0`、比較用baseは `2f06668923c493c0b3899dcaa8305916bed3e42a` です。両者で時系列solver、mesh変換、renderer、SMPL-Xの幾何コードは同じです。関連差分の中心はFastHMR対応とランタイム・型の移動で、保存されたGVHMR v2の63次元body poseには同じ演算を適用します。本runの実装HEADは `3f81fda3a8c7055cfe440226a5e155e47cf00cda` です。[実装PR](https://github.com/Motoki0705/tennis-lab/pull/2823)

clip_000のroot・heading・mesh maskと理由コードは完全一致し、位置の最大差は4.67 µmでした。clip_016はroot・heading maskと理由コードが一致し、ID 0のf646で40pxゲートを跨ぐmesh差が1行ありました。保存版39.996952px、CPU 40.004894pxです。rootの差は0.036 mmでした。保存版の幾何計算はCUDA、replayはCPUです。閾値を跨いだ数値差は確認済みで、その内訳は計算環境と停止点を切り分けていません。公開exportと採用配置のrenderer回転はclip_000で一致し、CPUのfit回転とrenderer復号の最大差は1.20e-7 rad未満でした。[pilot](pilot-metrics.json)

## 回転の先行診断と動画

- clip_064 ID 4 f1018→1019は、GVHMR rootのSO(3)相対角87.89°、配置後87.14°、export 87.14°でした。測定の骨盤と胸郭は約1.47°と−0.01°、顔で向きを決めた参照は0.73°です。補正yawは約0.93°しか変化せず、観測がこの隣接pairで安定している間にsourceの急変が残りました。source回転のcourt水平成分は53.27°。直前のフレームでは胴体観測にも欠測と大きな変動があり、区間全体の原因帰属にはその影響が残ります。
- clip_001 ID 0 f353–365は、測定胸郭の回転91.20°に対し、配置meshからの胸郭方向が同じ向きに80.19°回りました。sourceと最終rootの隣接ステップ最大は5.54°と5.69°です。4視点ではラケットを持つ選手の切り返しが見え、異常候補の単発ジャンプと区別して観察できました。
- clip_000 ID 6 f140は肩相対の手首速度9.35 m/sをもつスイング候補です。観測点と動画を同じframeで参照できます。clip_016 ID 3 f1007は長区間失敗からrootとmeshが復帰した時刻です。

図示例と数値は診断所見です。45°/frameなどの閾値はレビュー候補の抽出に使います。実動作の向き精度や誤反転率を示すラベルはありません。[事例の数値](example-metrics.json)

動画は元frameごとに4視点・測定3D骨格・公開mesh・source、補正、最終回転のグラフを表示します。H.264の全4本は73フレーム、29.970fpsの半速再生です。元MP4のSHAとPTSを各4視点で検証しました。動画本体は実装worktreeの `outputs/body-placement-study/{diagnostic-videos,preview}/` にあり、[3本の結果](diagnostic-videos.json) と [欠測境界](outage-video.json) がハッシュとframe範囲を記録します。

## 費用と比較する順序

clip_000（356フレーム）は配置・trace 12.12秒wall / 11.55 CPU秒、保存・照合まで18.96秒wall / 16.63 CPU秒、process peak RSS 1.31 GiB。clip_016は同じ範囲で117.21秒wall / 82.49 CPU秒、clip_064は145.13秒wall / 62.16 CPU秒でした。各条件のwall時間に同時実行の影響があり、CPU秒を予算の基準にします。

Pilotのfit CPUをフレーム数、その他をclip数で外挿すると、8本の単一条件は約5.4分、69本で約31分です。上限まで進む例があるため、clip_016のfit CPU単価を全体へ適用した例も約54分です。いずれもS0からの計画値です。

| 条件 | 予算の見方 |
| --- | --- |
| S0 / B0 | 固定入力のS0をB0にも再利用。 |
| S1 | 一括solveの上限200→800。上限比4を記録し、pivot clipで実nfevとCPUを計測。 |
| S2 | 2秒窓・0.5秒重複で1往復する初期案では、haloを除くblock対象フレーム総数が全長の約2.67倍。全区間の仕上げを加えた上限作業量の計画と、実測CPUを記録。 |
| S3 | S0失敗区間のみにS2の費用を加える。回復と新規棄却を別々に確認。 |
| B1 / B2 / R1 / R2 | 8本から始める。Bは同じ変数と位置項、RはSO(3)残差とJacobianの追加費用をpilotで測る。 |
| F / O / I / K | 残る症状に応じて代表例1本で測ってから広げる。GPU・学習は今回0。 |

S0–S3は元の目的関数で開始し、clip_016とvalidationで予備計測して、同じwall時間または残差評価量の上限を設けます。B/Rは位置項を固定します。今回のGVHMR rootの症例は最終回転を拘束する仮説に整合します。B/Rの因果比較は今後の測定で確認します。水平回転が残る場合はF1、再投影で残る肩腰の不整合にはF2/O1を検討します。Iは前後の競合解が残る場合に限ります。Kを検討するのは、身体区間の欠落が支配的で測定3Dだけで回復する価値を確認できる場合です。

再投影指標は、GVHMR入力視点とfitに使った観測を除いた固定データ内で計算します。4台を使ったtracking・校正には依存が残ります。pilotはjoint単位の除外観測が558点あり、frame全体で3D fitに採用されなかった視点の点は0でした。

## 再現

実行には上記の実装HEAD、meiji_4camのbenchmarks（v5とv1）、原収録ディレクトリ、body model資産が必要です。v1は来歴と内容ハッシュの照合にだけ使用します。`repro.sh` は原本と保存版を読み取り、新しい出力ディレクトリへ書きます。実行は長時間CPU jobとして扱います。

```bash
bash knowledge/runs/run-meiji-body-placement-diagnosis/repro.sh verify
bash knowledge/runs/run-meiji-body-placement-diagnosis/repro.sh run IMPLEMENTATION_CHECKOUT BENCHMARKS ORIGINAL_RECORDING BODY_MODELS NEW_OUTPUT
```

現在の記録は保存版69本の集計と先行動画までです。全69本のS0 replayと急変候補の集計が進行中です。
