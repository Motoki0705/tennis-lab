# 明治4カメラの身体配置ソルバと向きの時間項の比較

## 固定した入力と評価順

`protocol.json` に、比較開始前に固定した条件、指標、許容幅、代表窓と、phase 1後の設計変更を記録した。基盤は #2857（PR #2823）と #2858（PR #2825）。診断 #2829 はsplit、代表窓、入力の来歴と費用見積りの根拠に使う。比較は `meiji_4cam/multiview-v5` を読み取り専用で使用し、全目録の `sha256sum -c SHA256SUMS`、manifest、人物componentの配列・設定・実装識別をv1と照合する。geometry資産は保存版のSHA-256と照合する。上流モデルの推論と評価用の注釈を行わない。CPU、native FPS、同じclip内ID・観測・body入力・体型・位置項・自由度・gateを使う。

診断で固定済みのvalidation 4本（002・012・022・023）とtest 4本（028・040・048・056）を引き継ぐ。v5のseed 42のval/testから選ばれており、同一収録の早いブロックと遅いブロックを100秒以上離す。独立収録への汎化は判断できない。clip_016とclip_064は診断用とし、064は公開版のpinned testから今回のtest集計の対象外とする。先行診断で選ばれた代表窓も判定用のvalidationとtestの外で扱う。

v5の21,412ファイルと全69本のv1人物componentを照合した。012・015・026は人物componentの参照が変わり、人物のpayloadと配列ハッシュは一致した。`multiview_scene_inputs` の実装識別欄は両版で欠けていたため、照合には人物・alignment・calibrationのpayloadと配列ハッシュを使った。validationとtestの元収録時刻間隔は109.927秒。 [入力照合記録](input-receipt.json)

1. phase 1では、全69本のS系列の運用上の回復・棄却・費用と、validation・診断窓の上限200でのB/Rを計測した。全69本の運用集計にはtestに指定したclipも含まれる。固定test 4本の個別評価と、#2871のmaskによる参照heading採点はこの段階で未実施だった。
2. phase 1の非heading指標を確認した後、Sの選定を固定test外の65本に広げ、同じ65本でB0×S1・R1×S1・R2×S1を追加計測する。固定validation 4本の比較も併記する。
3. #2871が固定したmaskが利用できる版で、同じvalidationの採点と組合せ確認を行う。使用する採点規約、数値許容幅の適用、候補と採否基準を記録してコミットする。基準の確定後に固定testを一度だけ開き、B/R全条件と選定した組合せを評価する。

## phase 1後の設計変更

設計変更時に見た結果は、実行版 `94e6429ddac230a2446b9f9bc56b5c012e245604` の非heading指標まで。全69本のSの運用集計を確認した。#2871の参照headingとの一致と、固定test 4本の条件別の評価結果は未見。phase 1の設計・結果を証拠コミット `41811708df298dbc39e1d624f233bf66de05e6ff` に固定した。 [phase 1の実行目録](phase1/phase1-replay.json)

- **Sの選定**。固定testの028・040・048・056を除く65本を用いる。validation 4本と診断用016・064を含む。S0に対するroot・heading・meshの新規欠測がそれぞれ0 player-frameで、新規12 m/s棄却が0の条件を対象とする。全員mesh有効時刻が多い順、全員root有効時刻が多い順、残差作業量が少ない順に選ぶ。phase 1のvalidation 4本にはソルバの失敗例がなく、全69本でS1が回復したclip_016や、S2が新たに失敗したclip_030の差をその4本では評価できなかった。
- **S1上での向き比較**。B0×S1・R1×S1・R2×S1を同じ65本で計測する。一括solveの上限は800。R1/R2の最終回転SO(3)角加速度係数は0.05と0.20。B0×S1をphase 1のS1と照合し、向きの判定①–④、支持なし急変の減少、比較対象は同じS1を使うB0×S1に適用する。上限200でclip_012のR1、clip_023のR2、診断用008と064が非収束だったため、上限800での収束・coverageを確認する。phase 1の上限200の結果も保持する。
- **追加計測**。65本のcoverage、収束、費用、非収束区間と理由を保存する。固定validation 4本と、急変・旋回・スイングの既存診断窓では非heading指標を計測する。集計後にB0×S1・R1×S1を並べる4視点動画を2本以上生成する。既存の条件・指標・許容幅の数値を引き継ぐ。
- **検証範囲**。固定test 4本が追加replayの対象に入らないこと、同一clipで投入した条件の位置係数・入力ハッシュが一致すること、B0×S1とphase 1のS1の有効行・ソルバ診断が一致することを確認する。比較入力の拒否条件は小さいテスト例で確かめ、回転・replayの既存unitを再利用する。

## S軸と作業量を揃えた対照

目的関数はB0。S0は全支持区間を一括solveし、`max_nfev=200`。S1は同じ一括solveで上限800。S2は2秒の窓、0.5秒の重複、1往復、窓ごとの上限200で初期化し、上限200で全区間を仕上げる。S3はS0に失敗した区間だけS2を1回使う。時間項は全支持区間の分母を保つ。既存の採否判定（root速度12 m/sと1080p基準の最大胴体再投影40 pxを含む）を適用する。

S2とS3のそれぞれについて、clip単位の `solver_effort.work.totals.residual_values` を一括solveにも上限として与える。窓・再試行・境界診断を含む残差要素評価数を揃える。S1の支持区間ごとの残差長を `m`、収束などにより上限到達前に停止した評価回数を `k` とし、共通の `max_nfev=N` に対する区間の上限を `m×(1+min(N,k))`（初期costの評価を含む）とする。上限到達区間は `m×(1+N)` とする。上限合計が当該clipの短窓方式の実測予算以下になる最大の正整数 `N` を採用する。全区間が上限800までに停止したclipでは探索上限も800とし、早期停止の未消化分を記録する。対照でも同じreplayを通し、残差評価の実測が予算以下であることを確認する。

同じCPU replayのS0を基準に、回復と新規棄却を連続区間、player-frame、少なくとも一人が該当する時刻、全員有効に転じた時刻で示す。原因別の時刻数は評価部品の段階優先順を使う。全員がbodyとjoint支持を持つ時刻のcoverage、理由別の欠測長、区間の収束・失敗理由・近π件数、12 m/sとmesh gate、費用を記録する。clip_016 ID 3のf0–1005は別に示す。窓境界の前後2フレームと支持区間の境界で、隣接root位置・SO(3)相対角、位置・回転の加速度、再投影を通常部および同時刻のS0と比べる。無効frameを挟む場合は境界の欠測とし、復帰時の角度を記録する場合はgap長を併記する。

## B/R軸と非劣化判定

phase 1のB/Rは全条件でS0、一括上限200で比較した。位置の時間係数は0.05で、位置と補正yawのみを最適化する。B0は補正yaw加速度0.05、B1は向き項off、B2は補正yaw加速度0.20、R1とR2は最終回転のSO(3)角加速度をそれぞれ0.05と0.20で拘束する。B0/B2/R1/R2で対象と強度の効果を比べる。回転は `R[t+1] @ R[t].T` の主値対数をコート基底で評価する。

- 同じbody segment内の有効な隣接rootが45°以上変化した後側の行を急変候補とする。測定胸郭・骨盤・顔で符号を決めた胴体参照がすべて18°未満なら支持なし、どれかが18°以上なら観測に変化あり、いずれも判定できない場合は参照不足とする。これは急変の診断であり、#2871の参照headingへの一致採点とは別の指標。全有効行とB0との共通有効pairの両方で、件数と分母を出す。
- 隣接角と、角速度・角加速度のcourt Z成分（符号付き）、水平成分、両者の大きさを記録する。πまで1°以内も集計に入れる。coverage、理由別棄却、消費量を併記する。
- 代表の旋回は胸郭の隣接符号付き角を積算する。スイングでは6 stepの肩相対手首変位を時間で割り、同じ窓の胸郭回転を測定とmeshで比べる。validation/testの品質判定には、各clipの固定入力から同一segmentで選ぶ。測定胸郭の最大12 step掃引（各stepは18°未満、最低35°）と、測定手首の最大6 step速度（最低5 m/s）を各1窓選び、最も小さいID・開始frame・左手の順で同値を解消する。固定窓の欠測も記録する。
- 除外観測への再投影は、固定したカメラ校正・trackingのもとで、GVHMR入力視点と、三角測量から配置に使用した2D観測を除外する。joint単位・全jointがfit外の視点の点数、カメラ別と共通有効行での残差を示す。注釈なしの実映像で、向きの真の精度や完全に独立なカメラの評価は得られない。

判断は次の順序で行う。① root/heading/meshのplayer-frameと時刻coverageが全体で0.10 percentage point、個別clipで0.50 point以内の低下で、新規の12 m/s棄却が0であること。② 共通有効行の除外joint再投影p95の増加が2 px以内であること。③ B0が出せた固定計測窓の消失がなく、旋回の胸郭誤差とスイングの胸郭誤差の増加が各10°以内、肩相対の手首速度誤差の増加が1 m/s以内であること。④ #2871の規約で計測できる共通行での参照heading p95角度差の増加が5°以内であること。該当行がなく品質判定が欠ける場合はその事実を報告し、採用は確定しない。

Sの候補は固定test外の65本で、設計変更節の必須条件と順位を適用して選ぶ。固定validation 4本の非heading指標も参照できるよう残す。Rの候補はS1を揃えたvalidationで①–④と、共通有効pairで支持なし急変がB0×S1から1件以上減り、全有効pairで同件数が増えないことを満たす。支持なし急変数、参照heading p95、残差作業量、弱い係数の順で選ぶ。B1/B2はphase 1の比較対照。候補がない軸は既定維持と記録し、基準を通過しなかった理由を示す。

両軸の候補がある場合は、S0/候補S × B0/候補Rの4セルを固定し、同じvalidation/testと品質指標で確認する。位置・coverage/speedの副作用、支持なし急変、胸郭・手首運動と再投影の対応差で相互作用を読む。F/Oは水平回転残差やmesh gateで残った誤差の様相、Iは前後の競合解の証拠、Kは固定のbody入力不足が占める範囲で要否を判断する。

## 検証と動画

- 既存unitを再利用する。守る契約は、純yawで向き項の正規化が一致すること、合成データでsource急変を直しつつ急旋回を保つこと、窓・再試行・診断まで作業量に入り、欠測境界を跨がないこと。`test_temporal.py::{test_pure_yaw_matches_legacy_across_wrap_and_quaternion_sign,test_final_rotation_fit_corrects_source_flip_and_preserves_fast_turn,test_residual_work_includes_boundary_diagnostics_and_retries}`、`test_stages.py::test_motion_in_court_basis_preserves_fast_turn_and_boundaries`、`test_metrics.py`、`test_replay.py`をCPUで実行する。
- run内の検証では、条件による入力・位置項の変化、予算過剰、maskの違いによる見かけの急変低減、読込・描画時の時刻ずれを検出する。小さい手計算例と1clipのCPU計測を先に使い、全69本の外挿と実測を記録する。長時間の実行は親CLIのlocal jobを用いる。初回の全軸予算はCPU 8時間、GPUは今回使わない。
- 固定した急変・旋回・スイングの代表窓とclip_016 ID 3の欠測境界を、同一時刻・同じcropの4視点で並べる。B0と候補を同じ画面に置き、最終回転の時間変化とmesh平面投影を比べる。採点mask固定前の動画は探索用と明記する。Blender exportの頂点補間崩れ（clip_024など、#2743）は配置の棄却に数えない。

## CPU replayの再現

`repro.sh pin BENCHMARKS BODY_MODELS OUTPUT` で公開版と人物入力を確認する。`repro.sh pilot BENCHMARKS BODY_MODELS OUTPUT CPU_SECONDS [WORKERS]` で先行計測を行う。`repro.sh phase1 BENCHMARKS BODY_MODELS OUTPUT CPU_SECONDS [WORKERS]` で全69本のS系列、固定validationのB/R系列、初期動画を出力する。`BENCHMARKS` はv1とv5の親ディレクトリ、`BODY_MODELS` は保存版と同じ標準geometry資産、`OUTPUT` はworktreeの出力先。各コマンドを `parent.local_jobs start` に渡す。再実行では同じ入力とreplayコードのSHA-256を持つ完了済みclipを再利用し、残りのclipを処理する。

除外joint再投影はclip・カメラごとに同じmesh有効player-frameで比較する。共通行のp95差の最大を2 px幅と比べ、残差の点数とカメラ背後の点数を残す。全jointがfit外だった視点の点は補助診断に使う。

`replay/clip_*/report.json` に全設定・条件別の入力配列SHA-256・収束診断・費用を残す。`phase1/` の `solver-clips.csv` はclipごとの費用とcoverage、`coverage-changes.csv` は回復・新規棄却区間（終点排他）、`solver.json` は全clip集計と016の区間詳細。`validation-non-heading.json` は各clipの共通有効行と固定モーション窓を含む。動画のファイルハッシュ・fps・4視点の入力PTSは `preview/video-receipt.json` に残す。

phase 1の実行時のコードとprotocolは `94e6429ddac230a2446b9f9bc56b5c012e245604` にある。S1の追加計測は現行版の `replay_s1_orientation.py` で実行する。`--input-receipt` にphase 1の入力照合記録、`--phase1-replay` にphase 1の `replay/`、`--benchmark` にv5ディレクトリ、`--body-models` に照合済み資産、`--output` に追加計測専用の出力先を指定する。`tl parent-local-jobs start` から、`PYTHONPATH=.`、`PYTHONDONTWRITEBYTECODE=1`、OpenBLAS・MKL・OMPの1スレッド、空の `CUDA_VISIBLE_DEVICES` を設定して起動する。

B0×S1は同じ65本で再計測する。全clipでphase 1のS1と設定、入力配列SHA-256、coverage、欠測理由、計時を除く収束診断と作業量を照合する。固定validationでは保存済みのtrace全列を追加で照合する。clipごとの報告と描画用データを `s1-orientation/` に保存し、完了時に `s1-orientation-replay.json` を書く。追加計測の指標は終了通知後に集計する。

## 先行計測

clip_000でS0–S3・同予算の一括対照2条件・B1/B2/R1/R2が完走した。全10条件で入力配列のSHA-256が一致した。S0のroot・heading・mesh有効maskとroot棄却理由は保存版と一致し、有効root位置差のp95は2.01 µmだった。残差評価数はS2相当の上限1,460,877に対して一括対照689,496、S3相当の上限689,496に対して一括対照689,496だった。 [設定・費用・照合](pilot.json)

集計用ファイルの保存まで113.2 CPU秒、peak RSSは1.21 GiBだった。全体の費用見積もりは3.35 CPU時間。診断でのS0全69本のCPU時間に、先行計測の条件ごとの時間比を適用し、B/Rの追加対象と保存処理を加算した。全体の実測値と区別する。

clip_000 ID 6のスイングをB0/R1/R2の各4視点で描画した。測定骨格・配置mesh・最終回転の動きを同一画面で照合できる。79 frame、29.970 fps、元映像の半速で、4カメラの入力SHAとPTSを確認した。動画は `outputs/body-placement-sbr-comparison/pilot-preview/swing_clip_000.mp4` に保存した。 [動画の検証記録](pilot-video-receipt.json)

## 全69本のソルバ結果

実行版 `94e6429ddac230a2446b9f9bc56b5c012e245604` で69本・46,228時刻・184,912 player-frameを比較した。保存版とS0で、rootとheadingの有効maskと棄却理由は一致し、mesh gateだけ2行が異なった。回復・新規欠測は同一CPU実行のS0を基準とした。全clipで条件間の入力配列SHA-256が一致した。 [実行と照合](phase1/audit.json) · [replayのSHA-256目録](phase1/phase1-replay.json)

| 条件 | 収束区間 / 366 | 全員root有効時刻 | 全員mesh有効時刻 | root回復・新規欠測（player-frame） | mesh回復・新規欠測（player-frame） | 4人mesh時刻の回復・新規欠測 | 残差要素評価数 | replay CPU秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | 365 | 42,458 | 41,948 | 0・0 | 0・0 | 0・0 | 157,733,892 | 1,521.3 |
| S1 | 366 | 43,464 | 42,892 | 1,006・0 | 986・0 | 944・0 | 157,889,499 | 1,581.7 |
| S2 | 365 | 42,950 | 42,319 | 1,006・514 | 1,017・604 | 971・600 | 276,831,789 | 1,829.3 |
| S3 | 366 | 43,464 | 42,892 | 1,006・0 | 986・0 | 944・0 | 160,228,342 | 1,568.0 |
| S2と同予算の一括solve | 360 | 39,092 | 38,622 | 0・3,663 | 0・3,625 | 0・3,326 | 151,235,093 | 1,532.5 |
| S3と同予算の一括solve | 366 | 43,464 | 42,892 | 1,006・0 | 986・0 | 944・0 | 157,889,499 | 1,537.3 |

全clipの設定と費用を含む414行、条件・段階・集計単位ごとの回復と新規欠測の区間371行、収束診断の明細を保存した。期間の終了frameは排他的。全員がbody入力とjoint支持を持つ43,464時刻では、S1とS3で全員root有効となり、S0の42,458時刻を上回った。全条件で新規12 m/s棄却は0。S1/S3は従来solver失敗だった20行が40 px相当のmesh gateで棄却され、S0で有効なmeshを維持した。S2は40 px相当の棄却理由が110行で新たに発生し、31行で解消した。 [S0](phase1/solver-clips-S0.csv) · [S1](phase1/solver-clips-S1.csv) · [S2](phase1/solver-clips-S2.csv) · [S3](phase1/solver-clips-S3.csv) · [同予算・S2対照](phase1/solver-clips-whole_budget_s2.csv) · [同予算・S3対照](phase1/solver-clips-whole_budget_s3.csv) · [回復・新規欠測区間](phase1/coverage-changes.csv)

- **clip_016 ID 3 f0–1005**。S0は200回の上限で停止し、区間が全欠測になった。S1は203回で収束し、rootとheadingを1,006行、meshを986行回復した。S2は短窓後の全区間solveが4回で収束し、同じ有効行数を回復した。この区間の残差要素評価数はS0が1,042.6万、S1が1,058.1万、S2が254.6万、S3が1,292.0万。支持不足のf1006は残り、連続区間の終点を跨ぐ補間は行われなかった。
- **同予算の対照**。138組の一括solveが対応するclipの残差予算内に収まった。clip_016のS2予算1,600.9万に対し、一括solveは1,597.4万を使い、ID 3の区間が上限155回で停止した。S3予算2,080.2万に対し、一括solveは1,846.4万でS1と同じ有効行数を回復した。clipごとに上限を割り当て、早期停止で余った費用を別clipに振り替えていない。
- **全69本での費用と失敗**。S1はS0から残差評価が0.10%増え、全366区間が収束した。S2は評価数が75.5%増え、clip_030 ID 3 f0–513が仕上げの上限200回に達した。S3の再試行はclip_016だけで、残差評価はS0から1.58%増えた。最長の4人mesh欠測はS0の1,007 frameからS1/S3で320 frame、S2で515 frameになった。 [収束失敗明細](phase1/failed-support-intervals.json) · [区間別と費用の集計](phase1/solver.json)

窓端の前後2フレームで隣接値を集計した。対象となる時刻を揃え、各条件の有効行で分布を求めた。S3で短窓を使ったclip_016の時刻はS0で解が欠けていたため、同予算の一括solveと比べた。支持区間境界の隣接回転角p95はS0が2.57°、S1/S3が2.62°、S2が2.68°だった。 [境界・欠測長の集計](phase1/solver.json)

| 窓端の集計 | 隣接root移動 p95（cm） | 隣接SO(3)角 p95（°） | root加速度 p95（m/s²） | 角加速度 p95（rad/s²） | 最大胴体再投影残差 p95（px） |
| --- | ---: | ---: | ---: | ---: | ---: |
| S2の窓端 | 5.20 | 3.26 | 10.06 | 49.20 | 17.18 |
| 上と同じ窓端でのS0 | 5.18 | 3.18 | 10.01 | 47.91 | 17.05 |
| S2の窓端・支持境界から離れた時刻 | 5.05 | 3.09 | 9.96 | 46.05 | 17.71 |
| S3の窓端（clip_016） | 5.54 | 4.00 | 10.86 | 270.23 | 16.38 |
| 上と同じ窓端での一括solve | 5.54 | 4.02 | 10.86 | 270.60 | 16.40 |

replayとclip別証拠の保存に3.19 CPU時間、3並列で経過1時間51分35秒、workerの最大RSSは3.51 GiB。集計と動画を含むlocal jobは終了値0、経過1時間53分50秒だった。CPU計測はreplay側で行った。πから1°以内の隣接回転は全S条件の初期値で各1件、最終solve値では各0件だった。 [実行receipt](phase1/phase1-replay.json) · [集計ファイルのSHA-256](phase1/phase1-receipt.json) · [近πの件数](phase1/audit.json)

## 固定validationの非heading指標

4本・5,313時刻・21,252 player-frameで、位置項0.05、hip位置と補正yawの自由度、S0の上限200回、入力とgateを固定した。「支持なし」の共通pair欄は各条件とB0の双方で有効な隣接pairでのB0 → 当該条件の件数。`Δpx` は同じmesh有効player-frameにおける除外joint再投影p95の差のうち、clip・カメラを通した最大値。B0の7,461点を含め、validation全条件で、人物・frame単位で完全にfitから除外した視点の評価点は0だった。表の再投影はjoint単位の比較。 [B0](phase1/validation/B0.json) · [B1](phase1/validation/B1.json) · [B2](phase1/validation/B2.json) · [R1](phase1/validation/R1.json) · [R2](phase1/validation/R2.json)

| 条件 | 45°以上の急変　支持なし・観測変化・参照不足 | 共通pairで支持なし | 全員root有効時刻 | 全員mesh有効時刻 | mesh回復・新規欠測（player-frame） | Δpx | 残差要素評価数 | replay CPU秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 8・13・3 | 8 → 8 / 20,886 | 4,977 | 4,933 | 0・0 | 0.00 | 25,856,296 | 227.0 |
| B1 | 5・37・10 | 8 → 5 / 19,871 | 3,966 | 3,962 | 23・1,006 | 10.52 | 26,525,160 | 209.3 |
| B2 | 8・15・3 | 8 → 8 / 20,886 | 4,977 | 4,925 | 10・18 | 4.96 | 39,229,886 | 255.5 |
| R1 | 0・0・0 | 7 → 0 / 20,841 | 4,931 | 4,898 | 16・51 | 0.62 | 37,828,578 | 240.7 |
| R2 | 0・0・0 | 3 → 0 / 19,234 | 3,324 | 3,288 | 10・1,655 | 1.54 | 59,949,189 | 273.3 |

B2は支持なし急変を減らさなかった。R1/R2は共通有効pairに残った急変を減らした。R1ではclip_012 ID 3 f779–824が非収束で欠け、mesh有効時刻は全体で0.66ポイント低下した。R2ではclip_023 ID 4 f82–1734が非収束で欠け、mesh有効時刻は30.96ポイント低下した。両者とも0.10ポイントの全体許容幅を超えた。B1もclip_012 ID 1 f0–1015を失った。全条件で新規速度棄却とπから1°以内の有効隣接角は0だった。 [失敗の詳細](phase1/audit.json)

| 条件 | 角速度 縦・水平 p95（rad/s） | 角加速度 縦・水平 p95（rad/s²） | 旋回の胸郭誤差増加 最大（°） | スイングの胸郭誤差増加 最大（°） | スイングの手首速度誤差増加 最大（m/s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 3.31・1.20 | 39.93・30.45 | 0.00 | 0.00 | 0.000 |
| B1 | 6.51・1.21 | 593.60・31.29 | 1.78 | 9.29 | 0.446 |
| B2 | 3.30・1.20 | 39.46・30.39 | 2.63 | 1.43 | 0.000 |
| R1 | 2.95・1.19 | 12.76・30.74 | 4.68 | −0.15 | 0.083 |
| R2 | 2.72・1.17 | 9.72・29.05 | 9.50 | 1.73 | 0.082 |

角速度・角加速度の縦成分は絶対値で、分布の元記録には符号付きの分位点も保存した。誤差増加は各clipで固定した旋回・スイング窓でのB0との差。全条件が8窓のmesh出力を保持し、旋回とスイングの相対許容幅を満たした。B0でも測定上の手首速度を過小評価する窓があり、相対判定だけでは運動の絶対的な再現を示せない。

S1とS3はvalidationでS0と同じcoverage・残差作業量だった。S2はmeshを12行回復して1行を失い、全員mesh有効時刻が11増えた。支持なし急変は8件のまま、除外joint再投影p95の最大増加は0.059 px、固定運動窓の許容幅も満たした。全69本で確認したS2の新規solver失敗と、診断用clip_016でのS1/S3の回復も判定の資料に残した。 [S1 validation](phase1/validation/S1.json) · [S2 validation](phase1/validation/S2.json) · [S3 validation](phase1/validation/S3.json)

## 代表場面と動画

clip_008 ID 4 f523→524では、測定胸郭の変化1.17°に対してB0の最終rootが93.16°、B2で90.28°、B1で34.95°変化した。clip_064 ID 4 f1018→1019ではB0が87.14°、B2が87.39°、B1が78.25°。R1/R2は両clipで200回の上限に達し、問題の時刻を含む区間が欠測した。 [代表場面の数値](phase1/diagnostic-windows.json) · [不収束区間](phase1/audit.json)

clip_065の旋回では測定胸郭が−98.12°、B0/R1/R2のmeshが−112.46/−106.61/−98.78°。clip_001では測定が−91.20°、meshが−80.19/−75.06/−72.96°。どちらの旋回窓も3条件でmesh出力があった。 [旋回の数値](phase1/diagnostic-windows.json)

初回の診断スイング集計では候補frameを6 step窓の先頭に置いた。先行診断のframeは窓の中央なので、判定対象外の補足として、保存済みmeshと同じCOCO17 regressorから中央±3 frameを再計測した。初回窓では元の指標を胸郭0.001°・手首0.001 m/s以内で再現できた。 [先行診断の窓定義](../run-meiji-body-placement-diagnosis/diagnose.py) · [中央窓の数値](phase1/centered-swing-diagnostics.json)

| スイング窓 | 測定/B0/R1/R2の肩相対手首速度（m/s） | 測定/B0/R1/R2の胸郭回転（°） |
| --- | ---: | ---: |
| clip_050 ID 2 f723–729 | 12.80 / 0.15 / 0.14 / 0.13 | −14.46 / −1.44 / −0.49 / −0.35 |
| clip_000 ID 6 f137–143 | 9.35 / 4.09 / 4.13 / 4.17 | 52.36 / 14.94 / 16.78 / 17.97 |

4視点動画を7本生成した。急変2本、旋回2本、スイング2本はB0/R1/R2を同画面で比べる。欠測境界はS0–S3を並べた。いずれも元映像の半速で、4カメラの入力SHA・PTS、出力のframe数とSHAを確認した。動画は `outputs/body-placement-sbr-comparison/preview/` にあり、スイング動画の表示範囲には中央窓も含まれる。clip_008とclip_016では、測定骨格が表示されていてもsolver棄却時にmeshが無いことを画面で確認した。 [動画目録](phase1/video-receipt.json)

## 固定test外65本でのSの選定

028・040・048・056を除く65本、42,887時刻、171,548 player-frameを同じS0に対して集計した。新規欠測に関する列はplayer-frame数。S1とS3は全員mesh・rootの有効時刻が同数で、残差評価が2,338,843要素少ないS1が1位になった。S2はclip_030の514行を含む新規欠測で必須条件を外れた。固定validation 4本のSの表も保存している。 [固定65本と選定表](s1-orientation/solver-selection.json) · [固定validationのS1](phase1/validation/S1.json) · [S2](phase1/validation/S2.json) · [S3](phase1/validation/S3.json)

| 条件 | 全員mesh有効時刻 | 全員root有効時刻 | 新規欠測 root・heading・mesh | 新規12 m/s棄却 | 残差要素評価数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S0 | 38,887 | 39,366 | 0・0・0 | 0 | 148,458,042 |
| S1 | 39,831 | 40,372 | 0・0・0 | 0 | 148,613,649 |
| S2 | 39,261 | 39,858 | 514・514・601 | 0 | 257,569,914 |
| S3 | 39,831 | 40,372 | 0・0・0 | 0 | 150,952,492 |

## 上限800での向き比較

実行版 `c6798e91b3a301b2a5e62bd460e028816eb42320` で同じ65本・3条件を計測した。全195組の入力SHA-256、設定、coverage、費用と収束を保存した。B0×S1は全65本でphase 1のS1と設定・入力・coverage・欠測理由・計時を除くソルバ診断が一致し、固定validationの4本ではtraceの全列が一致した。replayのworker CPUは5,556.85秒（1.54時間）、local jobの経過は49分18.426秒、終了値は0だった。 [clip別の結果](s1-orientation/clip-metrics.csv) · [設定と内訳](s1-orientation/results.json) · [実行と照合のreceipt](s1-orientation/replay.json)

| 条件 | 収束 / 349区間 | 全員root有効時刻 | 全員mesh有効時刻 | B0比のmesh回復・新規欠測（player-frame） | 残差要素評価数 | replay CPU秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0×S1 | 349 | 40,372 | 39,831 | 0・0 | 148,613,649 | 1,559.9 |
| R1×S1 | 348 | 39,756 | 39,274 | 123・690 | 261,945,498 | 1,786.0 |
| R2×S1 | 346 | 38,029 | 37,558 | 117・2,659 | 435,832,383 | 2,043.0 |

R1はclip_008 ID 4 f0–625、R2はclip_015 ID 2 f0–827・clip_064 ID 4 f0–1251・clip_068 ID 1 f0–460で上限800に達した。65本でのroot欠測はR1で626行、R2で2,541行増えた。新規の12 m/s棄却は全条件で0だった。 [失敗区間と最終solveの理由](s1-orientation/results.json)

### 固定validationの非heading判定

全条件で21区間が収束し、root・headingの有効行は同じだった。上限200で非収束だったclip_012のR1は317回、clip_023のR2は319回で収束した。R1/R2とも共通有効pair 20,886組で支持なし急変を8件から0件に減らした。例えばclip_012 ID 3 f274→275では、B0の53.56°に対しR1は4.22°だった。 [固定validationの結果](s1-orientation/validation.json) · [上限200のR1](phase1/validation/R1.json) · [上限200のR2](phase1/validation/R2.json)

| 条件 | 全員mesh有効時刻 / 5,313 | clip内coverageの最大低下（ポイント） | 除外joint再投影p95の最大増加（px） | 旋回・スイング胸郭誤差の最大増加（°） | 手首速度誤差の最大増加（m/s） | 支持なし急変 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0×S1 | 4,933 | 0.000 | 0.000 | 0.00・0.00 | 0.000 | 8 |
| R1×S1 | 4,935 | 0.393 | 0.615 | 4.68・−0.15 | 0.083 | 0 |
| R2×S1 | 4,930 | 1.278 | 1.540 | 9.50・1.73 | 0.082 | 0 |

R1×S1は①–③と支持なし急変の基準を満たした。R2×S1はclip_012の全員mesh有効時刻が992から979に減り、clip内の0.50ポイント幅を外れた。全条件で固定の旋回・スイング8窓にmesh出力があり、完全にfitから除外された視点の評価点は0だった。角加速度の縦成分p95（絶対値）はB0/R1/R2で39.93/12.84/9.93 rad/s²、水平成分は30.45/30.82/30.80 rad/s²だった。 [判定の計算結果](s1-orientation/results.json) · [共通行の再投影と角速度の分布](s1-orientation/validation.json)

### 診断窓と4視点動画

| 場面 | B0×S1 | R1×S1 | R2×S1 |
| --- | ---: | ---: | ---: |
| clip_008 ID 4 f523→524の隣接SO(3)角 | 93.16° | 非収束 | 56.49° |
| clip_064 ID 4 f1018→1019の隣接SO(3)角 | 87.14° | 77.42° | 非収束 |
| clip_065 ID 0の旋回、測定胸郭 −98.12° | −112.46° | −106.61° | −98.78° |
| clip_001 ID 0の旋回、測定胸郭 −91.20° | −80.19° | −75.06° | −72.96° |

clip_008ではR1の出力が欠け、clip_064ではR1が526回で収束しても隣接角が45°を超えた。clip_008のR2は618回で収束し、56.49°の急変が残った。両スイング窓の描画用meshと測定配列は3条件ともphase 1の対応データとSHA-256が一致した。中央窓での測定手首とmeshの差も残り、clip_050では測定12.80 m/sに対してB0が0.15、R1が0.14 m/sだった。 [診断窓とgeometryの来歴](s1-orientation/results.json) · [中央に揃えたスイング値](phase1/centered-swing-diagnostics.json)

B0×S1とR1×S1の4視点動画を、急変・旋回・スイング各2本ずつ生成した。4台の入力SHA-256・PTSと、出力のフレーム数・fps・SHA-256を照合した。動画は `outputs/body-placement-sbr-comparison/preview-s1/<窓ID>/` にある。再現時は `render_comparison.py --s1-orientation --orientation R1 --window <窓ID>` に、追加計測の `--replay` とv5の `--benchmark`、`--input-receipt`、`--output` を渡す。 [動画目録](s1-orientation/videos.json)

`record_s1_orientation.py --verify` は追加計測とphase 1の照合、固定65本の選定表、非headingの判定表、動画の再照合を行う。リポジトリ直下でreplayと同じCPU環境を指定し、`--output` に元のrun出力先、`--destination` にこのrunの `s1-orientation/`、`--renderer-commit` に動画作成版 `183fe8706b08d996cce55dfdf117184c81cd5317` を渡す。validation表のclip別設定・coverage・費用はclip別CSVと設定表から辿れる。

## 次の評価の開始条件

#2871の採点maskがマージされた後に、同じvalidationから参照headingとの一致と採否を確定する。上限200のphase 1ではR1/R2が固定のcoverage条件を外れた。上限800での判定は追加計測に基づく。採否を固定した後にtestを一度評価する。body入力不足は、全S条件で同じ359 player-frame・排他的な240時刻だった。F/O/I/Kの判断は採点とtestの記録に結び付ける。

`record_phase1.py --verify` は、実行の全clip receipt、結果表、動画ファイル、条件差と作業量上限を再照合し、保持した証拠を再生成して照合する。`.venv/bin/python` でリポジトリ直下から実行し、`PYTHONPATH=.`、`PYTHONDONTWRITEBYTECODE=1`、OpenBLAS・MKL・OMPの1スレッドを環境に指定する。`--output` に `repro.sh` の `OUTPUT`、`--destination` にこのrunの `phase1/`、`--body-models` に入力照合済みの資産ディレクトリを渡す。保管時に条件ごとに表を分割し、CSVの改行とJSONのインデントを揃えた。実行直後の分割前ファイルのSHA-256は集計receiptにある。
