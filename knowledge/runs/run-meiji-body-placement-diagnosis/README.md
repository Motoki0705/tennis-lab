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

全69本・184,912 player-frameで、rootとheadingのmask、理由コードが一致しました。共通有効180,968行のroot位置差は中央値0.49 µm、p95 2.07 µm、最大0.412 mmです。meshの判定差は次の2行です。rootとheadingはどちらの行も有効でした。

| Clip・ID・frame | 保存版の最大胴体残差 | CPUの最大胴体残差 | Meshゲート |
| --- | ---: | ---: | ---: |
| 012・1・338 | 39.981190 px | 40.001423 px | 40 px |
| 016・0・646 | 39.996952 px | 40.004894 px | 40 px |

各行は40pxゲートを跨いで有効→無効になりました。保存版の幾何計算はCUDA、replayはCPUです。閾値を跨いだ数値差は確認済みで、その内訳は計算環境と停止点を切り分けていません。4人mesh有効は保存版41,949時刻、CPU版41,948時刻です。共通のbody・joint支持を持つ43,464時刻に限った場合も、各方式の有効時刻数は同じです。4人root・heading有効は両方式42,458時刻、新規の12m/s棄却は0でした。meshが1人以上欠けた連続区間は両方式で最長1,007フレーム、p95は保存版107.6、CPU版107.4フレームです。

CPUで収束した区間は365/366です。365区間に記録されたnfevの合計は4,671で、失敗区間のnfevと全区間のnjevは記録されていません。公開exportと採用済み配置の回転・位置・mesh maskは全69本で一致し、CPUのfit回転とrenderer復号の最大差は1.23e-7 rad未満でした。[集計](s0-summary.json) · [照合明細とtraceのSHA-256](s0-audit.json) · [pilot](pilot-metrics.json)

### レビュー修正後の再照合

全69本の測定は `3f81fda3a8c7055cfe440226a5e155e47cf00cda` で生成しました。レビュー修正後の `25a8ac6a7a49cee7efa7ef504d1bebb0864ab0b4` では、同じ固定入力からvalidation・test各4本と診断用clip_016の9本（39,472 player-frame）をCPUで再生しました。

root・heading・meshのmask、理由コード、位置と回転などを含むtraceの88項目を各clipで照合しました。配列の形状・型・値が全792項目で一致し、NaNの位置も一致しました。設定、coverage、保存版との差分も両HEADで同じでした。保存版とのmesh mask差は上表のclip_012とclip_016の2行です。9本の再実行と照合の所要は523.6秒でした。[照合結果](review-replay-comparison.json)

再生と保存版の各44区間で `solver.work` は未記録でした。旧形式のnfevが記録された43区間の合計は、再生が876、保存版が864です。旧形式のnjevは両方とも記録なしです。69本の旧形式の集計は上記の4,671 nfevです。[区間内訳](review-replay-comparison.json)

## 回転の診断と動画

全69本のtraceから1,685行を抽出しました。隣接frameの最終rootが45°以上動いた95行の内訳は、GVHMR root段階81、配置段階12、三角測量の左右/ID対応の兆候2です。時間項の評価対象となる同一segment内で175°以上の隣接SO(3)角はsource・fit・最終rootとも0でした。最終rootのジャンプを含まない表現wrapや、fitの前だけに見える変化も、段階別候補に含みます。

| 最初に変化が見えた段階 | 抽出行 |
| --- | ---: |
| 表現上のwrap | 1,567 |
| GVHMR root | 85 |
| 配置 | 12 |
| 区間境界 | 7 |
| 三角測量の左右・ID対応 | 5 |
| Local pose / twist | 0 |
| Export / renderer | 0 |
| 判定不能 | 9 |

測定した胸郭・骨盤・顔で符号を付けた方向がそれぞれ18°未満のまま、GVHMR root段階の45°以上の変化が最終fitに残った行は21件でした。GVHMR rootの45°以上の変化がfit後に45°未満となった行は4件です。segment境界の7行は、不連続を跨いだ角度を別に計測しています。

- 代表急変のclip_008 ID 4 f523→524では、測定の胸郭が1.17°、骨盤が1.05°、顔で決めた参照が1.11°動きました。GVHMR rootに80.37°の急変が現れ、配置後は93.16°、exportも93.16°でした。補正yawの変化は13.67°です。動画のmeshと測定骨格にずれが見えます。
- 代表旋回のclip_065 ID 0 f213–225では、測定胸郭が98.12°、配置meshの胸郭が同じ向きに112.46°回りました。sourceと最終rootの隣接ステップ最大は7.82°と7.69°です。clip_050 ID 2 f726は、肩相対の手首速度12.80 m/sで抽出したスイング候補です。通常区間は固定seedで6窓を抽出し、そのうちclip_021 ID 4 f208を描画しました。

- clip_064 ID 4 f1018→1019は、GVHMR rootのSO(3)相対角87.89°、配置後87.14°、export 87.14°でした。測定の骨盤と胸郭は約1.47°と−0.01°、顔で向きを決めた参照は0.73°です。補正yawは約0.93°しか変化せず、観測がこの隣接pairで安定している間にsourceの急変が残りました。source回転のcourt水平成分は53.27°。直前のフレームでは胴体観測にも欠測と大きな変動があり、区間全体の原因帰属にはその影響が残ります。
- clip_001 ID 0 f353–365は、測定胸郭の回転91.20°に対し、配置meshからの胸郭方向が同じ向きに80.19°回りました。sourceと最終rootの隣接ステップ最大は5.54°と5.69°です。4視点ではラケットを持つ選手の切り返しが見え、異常候補の単発ジャンプと区別して観察できました。
- clip_000 ID 6 f140は肩相対の手首速度9.35 m/sをもつスイング候補です。観測点と動画を同じframeで参照できます。clip_016 ID 3 f1007は長区間失敗からrootとmeshが復帰した時刻です。

上の分類は候補抽出です。独立した向きラベルは作成していないため、実動作の向き精度や誤反転率は未計測です。候補の全行は `outputs/body-placement-study/review/orientation_candidates.csv` にあり、[照合明細](s0-audit.json) にサイズとSHA-256を記録しました。[候補抽出設定・代表窓](review-windows.json) · [先行事例の数値](example-metrics.json)

代表動画5本は73フレーム、29.970fpsのH.264です。元frameごとに4視点・測定3D骨格・公開meshとsource・補正・最終回転のグラフを並べ、半速で再生します。元MP4のSHAとPTSを各4視点で検証しました。動画本体は実装worktreeの `outputs/body-placement-study/representatives/`、先行動画は同ディレクトリ群の `diagnostic-videos/` と `preview/` にあります。[代表動画のハッシュとframe範囲](representative-videos.json) · [先行3本](diagnostic-videos.json) · [欠測境界](outage-video.json)

## 費用と比較する順序

clip_000（356フレーム）は配置・trace 12.12秒wall / 11.55 CPU秒、保存・照合まで18.96秒wall / 16.63 CPU秒、process peak RSS 1.31 GiB。全69本の配置・traceは29.99 CPU分、保存・照合まで36.20 CPU分、peak RSS 2.20 GiBでした。clipあたりのwall時間は全処理でp50 38.08秒・p95 110.85秒、配置・traceでp50 27.06秒・p95 97.18秒です。69本のjobは52.01分で完了し、pilotの再生結果を再利用しました。wall時間には同時実行の影響もあります。

実測のS0単価は固定8本で6.89 CPU分（validation 4.32分、test 2.57分）でした。pilotからの外挿は8本で5.4分、69本で約31分だったため、次の費用見積りには全体と各splitの実測を使います。

| 条件 | 予算の見方 |
| --- | --- |
| S0 / B0 | 固定入力のS0をB0にも再利用。 |
| S1 | 一括solveの上限200→800。上限比4を記録し、pivot clipで実nfevとCPUを計測。 |
| S2 | 2秒窓・0.5秒重複で1往復する初期案では、haloを除くblock対象フレーム総数が全長の約2.67倍。全区間の仕上げを加えた上限作業量の計画と、実測CPUを記録。 |
| S3 | S0失敗区間のみにS2の費用を加える。回復と新規棄却を別々に確認。 |
| B1 / B2 / R1 / R2 | 8本から始める。Bは同じ変数と位置項、RはSO(3)残差とJacobianの追加費用をpilotで測る。 |
| F / O / I / K | 残る症状に応じて代表例1本で測ってから広げる。GPU・学習は今回0。 |

S0–S3は元の目的関数で開始し、clip_016とvalidationで予備計測して、同じwall時間または残差評価量の上限を設けます。B/Rは位置項を固定します。今回のGVHMR rootの症例は最終回転を拘束する仮説に整合します。B/Rの因果比較は今後の測定で確認します。水平回転が残る場合はF1、再投影で残る肩腰の不整合にはF2/O1を検討します。Iは前後の競合解が残る場合に限ります。Kを検討するのは、身体区間の欠落が支配的で測定3Dだけで回復する価値を確認できる場合です。

再投影指標は、GVHMR入力視点とfitに使った観測を除いて計算しました。69本でjoint単位の除外観測65,540点と、そのうち対象人物・frameで3D fitに使われなかった視点の156点を確認しました。4台を使ったtracking・校正には依存が残ります。

## 再現

実行には上記の実装HEAD、meiji_4camのbenchmarks（v5とv1）、原収録ディレクトリ、body model資産が必要です。v1は来歴と内容ハッシュの照合にだけ使用します。`repro.sh` は原本と保存版を読み取り、新しい出力ディレクトリへ書きます。実行は長時間CPU jobとして扱います。

```bash
bash knowledge/runs/run-meiji-body-placement-diagnosis/repro.sh verify
bash knowledge/runs/run-meiji-body-placement-diagnosis/repro.sh run IMPLEMENTATION_CHECKOUT BENCHMARKS ORIGINAL_RECORDING BODY_MODELS NEW_OUTPUT
```

9本の再照合は修正後の実装checkoutで実行します。`study` に固定 `manifest.json` と旧HEADの `s0-69/` がある出力先を指定します。

```bash
run=/path/to/record-checkout/knowledge/runs/run-meiji-body-placement-diagnosis
study=outputs/body-placement-study
output="$study/review-replay-2823-integrated"
manifest_sha=4dad8faee31e02bdb927db32f3b0ad92b9c3097dc2a34c2a2f0379cf326dbfda
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cohort=$(.venv/bin/python -c 'import json,sys; split=json.load(open(sys.argv[1]))["split"]; print(*split["validation"], *split["test"], "video_000/clip_016", sep=chr(10))' "$study/manifest.json")
clip_args=()
while IFS= read -r clip; do
    clip_args+=(--clip "$clip")
done <<< "$cohort"
.venv/bin/python "$run/study.py" scan \
    --benchmark data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5 \
    --manifest "$study/manifest.json" --manifest-sha256 "$manifest_sha" \
    --body-models ckpt/body_models "${clip_args[@]}" --output "$output"
.venv/bin/python "$run/verify_replay_revision.py" \
    --manifest "$study/manifest.json" --manifest-sha256 "$manifest_sha" \
    --reference "$study/s0-69" --rerun "$output" --output "$output/comparison.json" \
    --old-head 3f81fda3a8c7055cfe440226a5e155e47cf00cda \
    --new-head 25a8ac6a7a49cee7efa7ef504d1bebb0864ab0b4
```

全69本のtraceは `outputs/body-placement-study/s0-69/clip_*/stages.npz` に保存しました。別の解析で公開版E0を参照する場合は、`saved_*` と `exported_root_body_to_court` を使います。S0 CPU版の状態と姿勢は、それぞれCPU版のmaskと対応する列を使います。
