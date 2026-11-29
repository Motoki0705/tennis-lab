# 明治4カメラの身体配置ソルバと向きの時間項の比較

## 固定した入力と評価順

`protocol.json` に、比較開始前の条件、指標、許容幅、代表窓を固定した。基盤は #2857（PR #2823）と #2858（PR #2825）。診断 #2829 はsplit、代表窓、入力の来歴と費用見積りの根拠に使う。比較は `meiji_4cam/multiview-v5` を読み取り専用で使用し、全目録の `sha256sum -c SHA256SUMS`、manifest、人物componentの配列・設定・実装識別をv1と照合する。geometry資産は保存版のSHA-256と照合する。上流モデルの推論と評価用の注釈を行わない。CPU、native FPS、同じclip内ID・観測・body入力・体型・位置項・自由度・gateを使う。

診断で固定済みのvalidation 4本（002・012・022・023）とtest 4本（028・040・048・056）を引き継ぐ。v5のseed 42のval/testから選ばれており、同一収録の早いブロックと遅いブロックを100秒以上離す。独立収録への汎化は判断できない。clip_016とclip_064は診断用とし、064は公開版のpinned testから今回のtest集計の対象外とする。先行診断で選ばれた代表窓も判定用のvalidationとtestの外で扱う。

v5の21,412ファイルと全69本のv1人物componentを照合した。012・015・026は人物componentの参照が変わり、人物のpayloadと配列ハッシュは一致した。`multiview_scene_inputs` の実装識別欄は両版で欠けていたため、照合には人物・alignment・calibrationのpayloadと配列ハッシュを使った。validationとtestの元収録時刻間隔は109.927秒。 [入力照合記録](input-receipt.json)

1. #2871の採点maskを使わず、全69本のS系列の運用上の回復・棄却・費用を集計する。この母集団の記述統計にはtestに選んだclipも含まれる。候補と許容幅の決定にはvalidation 4本の専用表だけを使う。B/Rのvalidationと診断窓で、参照headingとの一致を除く指標を計測する。
2. #2871が固定したmaskが利用できる版で、同じvalidationの採点と組合せ確認を行う。使用する採点規約、数値許容幅の適用、候補と採否基準を記録してコミットする。基準の確定後に固定testを一度だけ開き、B/R全条件と選定した組合せを評価する。

## S軸と作業量を揃えた対照

目的関数はB0。S0は全支持区間を一括solveし、`max_nfev=200`。S1は同じ一括solveで上限800。S2は2秒の窓、0.5秒の重複、1往復、窓ごとの上限200で初期化し、上限200で全区間を仕上げる。S3はS0に失敗した区間だけS2を1回使う。時間項は全支持区間の分母を保つ。既存の採否判定（root速度12 m/sと1080p基準の最大胴体再投影40 pxを含む）を適用する。

S2とS3のそれぞれについて、clip単位の `solver_effort.work.totals.residual_values` を一括solveにも上限として与える。窓・再試行・境界診断を含む残差要素評価数を揃える。S1の支持区間ごとの残差長を `m`、収束などにより上限到達前に停止した評価回数を `k` とし、共通の `max_nfev=N` に対する区間の上限を `m×(1+min(N,k))`（初期costの評価を含む）とする。上限到達区間は `m×(1+N)` とする。上限合計が当該clipの短窓方式の実測予算以下になる最大の正整数 `N` を採用する。全区間が上限800までに停止したclipでは探索上限も800とし、早期停止の未消化分を記録する。対照でも同じreplayを通し、残差評価の実測が予算以下であることを確認する。

同じCPU replayのS0を基準に、回復と新規棄却を連続区間、player-frame、少なくとも一人が該当する時刻、全員有効に転じた時刻で示す。原因別の時刻数は評価部品の段階優先順を使う。全員がbodyとjoint支持を持つ時刻のcoverage、理由別の欠測長、区間の収束・失敗理由・近π件数、12 m/sとmesh gate、費用を記録する。clip_016 ID 3のf0–1005は別に示す。窓境界の前後2フレームと支持区間の境界で、隣接root位置・SO(3)相対角、位置・回転の加速度、再投影を通常部および同時刻のS0と比べる。無効frameを挟む場合は境界の欠測とし、復帰時の角度を記録する場合はgap長を併記する。

## B/R軸と非劣化判定

全条件でS0、一括上限200、位置の時間係数0.05、位置と補正yawのみを最適化する。B0は補正yaw加速度0.05、B1は向き項off、B2は補正yaw加速度0.20、R1とR2は最終回転のSO(3)角加速度をそれぞれ0.05と0.20で拘束する。B0/B2/R1/R2で対象と強度の効果を比べる。回転は `R[t+1] @ R[t].T` の主値対数をコート基底で評価する。

- 同じbody segment内の有効な隣接rootが45°以上変化した後側の行を急変候補とする。測定胸郭・骨盤・顔で符号を決めた胴体参照がすべて18°未満なら支持なし、どれかが18°以上なら観測に変化あり、いずれも判定できない場合は参照不足とする。これは急変の診断であり、#2871の参照headingへの一致採点とは別の指標。全有効行とB0との共通有効pairの両方で、件数と分母を出す。
- 隣接角と、角速度・角加速度のcourt Z成分（符号付き）、水平成分、両者の大きさを記録する。πまで1°以内も集計に入れる。coverage、理由別棄却、消費量を併記する。
- 代表の旋回は胸郭の隣接符号付き角を積算する。スイングでは6 stepの肩相対手首変位を時間で割り、同じ窓の胸郭回転を測定とmeshで比べる。validation/testの品質判定には、各clipの固定入力から同一segmentで選ぶ。測定胸郭の最大12 step掃引（各stepは18°未満、最低35°）と、測定手首の最大6 step速度（最低5 m/s）を各1窓選び、最も小さいID・開始frame・左手の順で同値を解消する。固定窓の欠測も記録する。
- 除外観測への再投影は、固定したカメラ校正・trackingのもとで、GVHMR入力視点と、三角測量から配置に使用した2D観測を除外する。joint単位・全jointがfit外の視点の点数、カメラ別と共通有効行での残差を示す。注釈なしの実映像で、向きの真の精度や完全に独立なカメラの評価は得られない。

判断は次の順序で行う。① root/heading/meshのplayer-frameと時刻coverageが全体で0.10 percentage point、個別clipで0.50 point以内の低下で、新規の12 m/s棄却が0であること。② 共通有効行の除外joint再投影p95の増加が2 px以内であること。③ B0が出せた固定計測窓の消失がなく、旋回の胸郭誤差とスイングの胸郭誤差の増加が各10°以内、肩相対の手首速度誤差の増加が1 m/s以内であること。④ #2871の規約で計測できる共通行での参照heading p95角度差の増加が5°以内であること。該当行がなく品質判定が欠ける場合はその事実を報告し、採用は確定しない。

Sの候補は急変を増やさず①–④を満たし、validationのroot/mesh coverageの少なくとも一つを改善するか、残差作業量を5%以上減らすものとする。mesh、rootの時刻coverage、残差作業量の順で選ぶ。改善イベントがvalidationにない場合でも、診断用016は上限不足の機序の証拠として別に報告する。Rの候補は①–④と、共通有効pairで支持なし急変がB0から1件以上減り、全有効pairで同件数が増えないことを満たす。支持なし急変数、参照heading p95、残差作業量、弱い係数の順で選ぶ。B1/B2は比較対照。候補がない軸は既定維持と記録し、基準を通過しなかった理由を示す。

両軸の候補がある場合は、S0/候補S × B0/候補Rの4セルを固定し、同じvalidation/testと品質指標で確認する。位置・coverage/speedの副作用、支持なし急変、胸郭・手首運動と再投影の対応差で相互作用を読む。F/Oは水平回転残差やmesh gateで残った誤差の様相、Iは前後の競合解の証拠、Kは固定のbody入力不足が占める範囲で要否を判断する。

## 検証と動画

- 既存unitを再利用する。守る契約は、純yawで向き項の正規化が一致すること、合成データでsource急変を直しつつ急旋回を保つこと、窓・再試行・診断まで作業量に入り、欠測境界を跨がないこと。`test_temporal.py::{test_pure_yaw_matches_legacy_across_wrap_and_quaternion_sign,test_final_rotation_fit_corrects_source_flip_and_preserves_fast_turn,test_residual_work_includes_boundary_diagnostics_and_retries}`、`test_stages.py::test_motion_in_court_basis_preserves_fast_turn_and_boundaries`、`test_metrics.py`、`test_replay.py`をCPUで実行する。
- run内の検証では、条件による入力・位置項の変化、予算過剰、maskの違いによる見かけの急変低減、読込・描画時の時刻ずれを検出する。小さい手計算例と1clipのCPU計測を先に使い、全69本の外挿と実測を記録する。長時間の実行は親CLIのlocal jobを用いる。初回の全軸予算はCPU 8時間、GPUは今回使わない。
- 固定した急変・旋回・スイングの代表窓とclip_016 ID 3の欠測境界を、同一時刻・同じcropの4視点で並べる。B0と候補を同じ画面に置き、最終回転の時間変化とmesh平面投影を比べる。採点mask固定前の動画は探索用と明記する。Blender exportの頂点補間崩れ（clip_024など、#2743）は配置の棄却に数えない。

## CPU replayの再現

`repro.sh pin BENCHMARKS BODY_MODELS OUTPUT` で公開版と人物入力を確認する。`repro.sh pilot BENCHMARKS BODY_MODELS OUTPUT CPU_SECONDS [WORKERS]` で先行計測を行う。`repro.sh phase1 BENCHMARKS BODY_MODELS OUTPUT CPU_SECONDS [WORKERS]` で全69本のS系列、固定validationのB/R系列、初期動画を出力する。`BENCHMARKS` はv1とv5の親ディレクトリ、`BODY_MODELS` は保存版と同じ標準geometry資産、`OUTPUT` はworktreeの出力先。各コマンドを `parent.local_jobs start` に渡す。再実行では同じ入力とreplayコードのSHA-256を持つ完了済みclipを再利用し、残りのclipを処理する。

除外joint再投影はclip・カメラごとに同じmesh有効player-frameで比較する。共通行のp95差の最大を2 px幅と比べ、残差の点数とカメラ背後の点数を残す。全jointがfit外だった視点の点は補助診断に使う。

`replay/clip_*/report.json` に全設定・条件別の入力配列SHA-256・収束診断・費用を残す。`phase1/` の `solver-clips.csv` はclipごとの費用とcoverage、`coverage-changes.csv` は回復・新規棄却区間（終点排他）、`solver.json` は全clip集計と016の区間詳細。`validation-non-heading.json` は各clipの共通有効行と固定モーション窓を含む。動画のファイルハッシュ・fps・4視点の入力PTSは `preview/video-receipt.json` に残す。

## 先行計測

clip_000でS0–S3・同予算の一括対照2条件・B1/B2/R1/R2が完走した。全10条件で入力配列のSHA-256が一致した。S0のroot・heading・mesh有効maskとroot棄却理由は保存版と一致し、有効root位置差のp95は2.01 µmだった。残差評価数はS2相当の上限1,460,877に対して一括対照689,496、S3相当の上限689,496に対して一括対照689,496だった。 [設定・費用・照合](pilot.json)

集計用ファイルの保存まで113.2 CPU秒、peak RSSは1.21 GiBだった。全体の費用見積もりは3.35 CPU時間。診断でのS0全69本のCPU時間に、先行計測の条件ごとの時間比を適用し、B/Rの追加対象と保存処理を加算した。全体の実測値と区別する。

clip_000 ID 6のスイングをB0/R1/R2の各4視点で描画した。測定骨格・配置mesh・最終回転の動きを同一画面で照合できる。79 frame、29.970 fps、元映像の半速で、4カメラの入力SHAとPTSを確認した。動画は `outputs/body-placement-sbr-comparison/pilot-preview/swing_clip_000.mp4` に保存した。 [動画の検証記録](pilot-video-receipt.json)
