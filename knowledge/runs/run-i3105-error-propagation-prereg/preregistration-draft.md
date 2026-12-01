# V6のボール・イベント誤差が統計に伝わる経路の事前登録案

`meiji_4cam/video_000` の multiview-v6 を対象に、ボールの2D・3D観測とイベント列の誤差が、幾何特徴、ポイント判定、スコア、統計の値と母集団をどう変えるかを調べる。測定の開始条件は、全69クリップの生成・品質監査・公開の完了。観測位置、被覆、連続性、分類、局在のどれが効くかを、同じ試合・クリップ・条件内の対応比較で確かめる。静的監査の版は `7a3e0f66d8a6b7f3ee9c0b9d97ba17a678006dc3`。計算費用は既存記録からの外挿で、V5・V6のデータを使った新規計測は0件。 [親計画 #2748](https://github.com/Motoki0705/tennis-lab/issues/2748) · [開始条件の合意](https://github.com/Motoki0705/tennis-lab/issues/2748#issuecomment-7304982034) · [V6公開 #2882](https://github.com/Motoki0705/tennis-lab/issues/2882) · [準備 #3105](https://github.com/Motoki0705/tennis-lab/issues/3105)

## 現行経路と介入点

ボールと人物の保存済み配列で `ObservationClip` を組むと、`rule_stream()` が球・人物から3クラスと検出根拠を作る。`infer_points()` が区間、サーブ試行、終端と勝者側を求め、`assign_rule_teams()` がS3の帰属を使ってA/Bへ結ぶ。`reconstruct_auto_ledger()` がP0から候補を更新する。S4の `extract_geometry()` は球と選択されたイベントから打点、速度、飛行区間、ネット面交差、着地とライン候補を計算し、打者・帰属・ポイントとともに共通の統計エンジンへ入る。`oracle_clip` は1クリップ1ポイントを宣言する条件、`observed` は与えられたクリップ内で開始・終端を推定する条件。どちらも収録全長の映像のみからの推定とは区別する。 [観測とラベル分離](../../../src/tennis_scene/analytics/point_outcome/inputs.py#L142) · [ルールイベントとポイント推定](../../../src/tennis_scene/analytics/point_outcome/auto_point.py#L135) · [A/Bの帰属](../../../src/tennis_scene/analytics/db/auto_points.py#L185) · [スコア候補](../../../src/tennis_scene/analytics/point_outcome/auto_score.py#L253) · [S4幾何](../../../src/tennis_scene/analytics/geometry.py#L939)

| 介入 | 現行コードで置き換える境界 | 再計算する範囲 | 接続できない経路と必要なアダプター |
| --- | --- | --- | --- |
| B1 画素ノイズ・系統偏り | 外部位置のネイティブ画素 `uv_px[V,T,2]` と採用mask。`update_clip()` が呼ぶ `triangulate_annotation_positions()` の直前。 | 画面内採否、採用視点、3D・有効性・棄却理由・再投影を再計算。選抜した条件は切り分け2・3へ渡す。 | Auto ingestは`scene_assembly`の3Dを読む。校正・カメラ順・半回転・座標変換と外部位置の来歴を照合する2D入力アダプター、および3Dの受け渡しが必要。 [外部位置のfit](../../../src/tennis_scene/pipeline/imports/external_ball_update.py#L358) · [3D読込](../../../src/tennis_scene/analytics/point_outcome/inputs.py#L142) |
| B2 2D欠測 | 同じfitの採用mask。視点内独立、連続ブロック、視点単位、複数視点の共有ブロックを作る。 | 欠測を各カメラ・フレームの理由に反映し、残った2視点以上からfit。使用視点・3D連続性・下流はB1と同じ。 | 保存済み3Dのmaskだけの変更では視点間相関も復元不能の過程も再現できない。B1のアダプターで時刻を変えずに視点別maskを更新し、補完の来歴を保存する。 [採用maskと理由](../../../src/tennis_scene/pipeline/components/ball/annotation_triangulation.py#L42) |
| B3 誤検出・誤候補・外れ値 | 採用後の1点を外れ座標へ置換、または欠測へ誤検出座標を追加。候補競合を測る枝は保存済み候補を `BallPointsModule.process()` または `select_multiview_candidates()` の前に渡す。 | 採用後の枝はB1と同じ等重みfit。候補枝は該当する選択・受理を再生し、`reconstruct_ball()` で再投影・高さ・速度・点数の規則を再適用。実測予測の座標・欠測・外れを別条件で照合する。 | 1点の外部注釈や3Dから閾値前候補・scoreを復元できない。候補とscoreが保存された軸を照合するアダプターが必要。候補枝には同じ選択器・solverの無劣化対照を置く。 [点選択](../../../src/tennis_scene/pipeline/components/ball/ball_points.py#L191) · [C10候補の再生](../run-i3029-ball-acceptance-multiview/replay_candidates.py#L220) · [検出器経路のfit](../../../src/tennis_scene/pipeline/components/ball/ball_reconstruction.py#L41) |
| B4 3D位置・系統誤差・jitter | C11の `BallSamples` → `gaussian_error()`。時刻相関を持つjitterと軸方向の一定偏りには摂動生成を追加する。 | 劣化座標で打者候補・球速・飛行区間・ライン・打点・着地・ビンを計算。切り分け3ではイベントのscore・根拠・coverageから状態機械、P0、統計まで再生する。 | C11の `replay()` はポイント採点まで。切り分け2の固定イベント接続と、スコア・統計を再生成するための3D入力・DB連携が必要。 [劣化API](../../../src/tennis_scene/evaluation/ball3d/degradation.py#L118) · [C7/C11共通再生](../run-i2992-auto-ball-coverage/evaluate.py#L107) |
| B5 3D欠測 | `uniform_missing()`、`valid_block_starts()`、`eligible_gap_anchors()`、`event_gap()`、`retain_annotations()`。ランダム、連続、サーブ・返球・終端の各近傍でmaskを操作する。 | B4と同じ。観測・利用可能mask、欠測理由、連続飛行区間を更新する。イベントを再検出する枝では、その時点で得られた観測からイベントcoverageも再計算する。 | C11の `retain_annotations()` は保持した実観測だけを利用可能にする。補完由来の有効点がある場合は両maskを受け渡せるアダプターが必要。近傍欠測の指定に使う正解時刻は劣化入力の生成側で保持する。 [C11の差し替え](../run-i3033-auto-ball-degradation/conditions.py#L103) · [劣化API](../../../src/tennis_scene/evaluation/ball3d/degradation.py#L47) |
| E1 FN | `EventStream.events` の既知接触行を削除。クラス別に一様、またはサーブ・終端等に集中させる。 | 時刻と種類から飛行区間、打者、役割、ライン候補を作り直す。状態機械へ渡せる枝では境界・試行・終端・勝者を再推定し、P0と統計を更新する。 | 注釈・モデルstreamを `infer_points()` へ直接渡せない。ルールの削除診断は残った本物の検出根拠を使えるが、編集したstreamとして出典を保存する。FN単独では観測できた区間のcoverageを固定する。 [イベント契約](../../../src/tennis_scene/analytics/events.py#L20) · [状態機械の入口](../../../src/tennis_scene/analytics/point_outcome/auto_point.py#L358) |
| E2 FP・重複 | 同じイベント境界で新規IDの接触を追加。ランダム時刻、実測FPの分布に合わせた時刻、既存行の近傍に追加する場合を比べる。 | E1と同じ。追加接触による飛行分割、誤った打球帰属、余分なポイント候補、曖昧な時系列を追う。 | `rule:{frame}:{kind}` とSceneResultの疎な表では同一frame・kindの2行を表現できない。衝突は編集ログに記録し、近接重複は別フレームと一意IDを持つ実験用streamで比較する。汎用streamが別IDで受理する同時刻の重複を採点する場合も、時刻で一意化するC5の照合をID単位へ拡張する。追加行のside・詳細意味・根拠は当該条件の観測に限る。 [ルール行の検査](../../../src/tennis_scene/analytics/point_outcome/auto_point.py#L175) · [C5の対応](../../../src/tennis_scene/analytics/comparison/inputs.py#L182) |
| E3 粗分類と詳細意味の誤り | `GeometryEvent.kind` のShot/Bounce/Net入れ替えと、詳細注釈armの同一kind内のsubtype編集を独立に指定する。 | E1と同じ。詳細armではサーブ開始・レット・ネットフォルトなどの決定に使う意味も更新される。 | 3クラスには詳細subtypeがない。kind変更時に互換性のないsubtype・side・動作根拠を破棄するイベントアダプターが必要。詳細armは元の注釈を入力とする診断として扱う。 [イベントの型検査](../../../src/tennis_scene/analytics/geometry.py#L41) · [試行結果の規則](../../../src/tennis_scene/analytics/point_outcome/rules.py#L148) |
| E4 時刻ずれ | 同じstreamでネイティブframeをずらす。fractional timeがある場合は一緒に移し、`frame / fps` とmsを保存する。 | 新時刻で側・打者・片側速度・支持・飛行区間を取り直す。状態機械の区間・順序・試行・終端、P0と統計を更新する。 | 元時刻のrule `features`・`flags`・IDを流用すると旧時刻を根拠に判定する。移動先で独立に得られる根拠を作るアダプターが必要。範囲外・衝突・coverage外は介入ログと理由に残す。 [時刻とイベント](../../../src/tennis_scene/analytics/geometry.py#L41) · [打者側とサーブ候補](../../../src/tennis_scene/analytics/point_outcome/inputs.py#L228) |
| E5 実測・複合 | 固定した実測予測の `ball_event_predictions.v1` または同等の出力。人工介入の組み合わせはE1〜E4と同じ境界で作る。 | 同じ母集団でTP/FP/FN、局在、接触数、打者・幾何を比較。ポイント・P0・統計は必要な根拠を渡せる枝で再計算する。 | `ModelEvents` は別schemaとscene assemblyのpinを要求する。モデル入力と時刻・coverageの変換が必要。モデルにはルール検出器の速度・gap等の根拠がないため、現行Autoはポイントを生成せず、スコアも止まる。Refinerを再実行する場合、pipelineモジュールの入口は注釈なしのSceneResult v2 assembly。3D有効点がない場合は推論不可の理由を記録する。 [Refiner出力と入力](../../../src/tasks/ball_refiner_3d/inference/scene.py#L28) · [モデル取込契約](../../../src/tennis_scene/analytics/ingest/auto.py#L115) · [ポイント取込の分岐](../../../src/tennis_scene/analytics/ingest/auto_store.py#L54) |

### 既存部品の再利用と接続条件

| 境界 | 再利用できること | 接続時に必要な作業 |
| --- | --- | --- |
| 固定2Dと3D | C9の `reference_2d()` はsceneの `ball_uv`・`ball_vis` をネイティブ画素へ戻す。C9/C10の段階別証拠は候補・受理・二視点・3D復元で脱落した位置の診断に使える。C7の `match_donor_frames()`、`compare_ball()`、`span_coverage()` は時刻照合、観測と利用可能の別集計、連続性に使える。 | クリップ、元フレームと同期、解像度と画素変換、視点順、投影行列をV6のpinで照合する。注釈JSONの有効な画素と元ステータスを別々に運ぶ。 `reference_views()` の3D再投影による参照は診断専用とし、欠けた2D入力・独立確認2Dの補填を防ぐ。投影行列をfitし直すと球だけの介入から外れる。 [C9参照](../run-i3021-ball3d-stage-diagnosis/diagnose.py#L152) · [再投影参照](../../../src/tennis_scene/evaluation/ball3d/stages.py#L25) · [球coverage API](../../../src/tennis_scene/evaluation/ball3d/coverage.py#L83) |
| 3Dの受け渡し | インメモリの `ObservationClip.hitter_scene()`・`ObservationClip.trajectory()` に球配列とmaskを渡せる。C11はこれをポイントの再生に使った。 | 介入後の座標・mask・理由・使用視点を同じ版に束縛する。補完由来を扱う場合は `BallTrajectory.estimated` と実測・利用可能maskを適切な利用先まで渡す。標準のAuto readerは球の位置と `ball_3d_valid` を読み、`trajectory()` は `estimated` を渡さない。C11の評価用の配列差し替えをDBへ流用するには、条件ごとにassemblyと依存のpinを作り直す必要がある。 [観測契約](../../../src/tennis_scene/analytics/point_outcome/inputs.py#L62) · [BallTrajectory](../../../src/tennis_scene/analytics/geometry.py#L113) |
| イベントと状態機械 | `ModelEvents.stream()` → `persist_auto_ingest()` でモデル由来の接触を記録し、打者・S4幾何・対応する接触統計まで進める。実装テストは接触数を参考推定として出し、ポイント行がなくスコアが停止することも検査する。詳細注釈は `replay_annotation()` → `predict_point(mode="oracle_v4")` でポイント推定の診断に使える。 | 3クラスの正直な入力を `predict_point()` に与えるには、改変後の球・人物観測から側、速度、飛行の連続性、サーブ・再試行候補を根拠付きで作り、未知と矛盾を保留できる評価用アダプターが要る。`rule_contacts()` と `_validate_rule_point()` は現在のrule producerと根拠・来歴を要求する。評価結果を永続化する場合はその入力方針・検証契約も要る。Hybridの注釈streamに `point_rule` を指定する接続は既存方針で拒否される。 [モデル取込の結合テスト](../../../tests/integration/tennis_scene/analytics/test_auto_postgres.py#L744) · [注釈再生](../../../src/tennis_scene/analytics/comparison/substitutions.py#L163) · [ルール根拠の検証](../../../src/tennis_scene/analytics/input_policy.py#L236) · [モード契約](../../../src/tennis_scene/analytics/README.md#event-streams-and-input-policies) |
| ポイント・スコア・DB比較 | C5の `Substitutions.build()` は選択した事実をそろえて集計する比較用の実装。`read_statistics_tables()`、`aggregate_statistics()`、`index_cells()`・`compare_cells()` を再利用できる。`generate_statistics()` は実DBで同じ集計とgenerationの来歴を保存し、C8はダンプ復元後に同じ `metric_snapshots` のCSVを照合した。 | C5のCLIは同じreleaseから作った4スコープ、固定時刻、既存rule、GT/Hybridの確認済みpoint、同じ選手のpinを前提とする。異なる介入assemblyや任意streamを渡す汎用CLIは未接続。条件別の入力投影とID・根拠の付け直し、または整合する派生releaseを用意し、隔離したDBスコープで少数条件を照合する。スコアはポイント候補とS3から時系列順に再生し、各条件のテーブルから生成する。ダンプのバイト一致は同一スナップショットの再現性検証に使い、条件の効果は共通キーと片側だけのセルで比べる。 [C5実装 #2998](https://github.com/Motoki0705/tennis-lab/pull/2998) · [C5記録 #3008](https://github.com/Motoki0705/tennis-lab/pull/3008) · [セル比較](../../../src/tennis_scene/analytics/comparison/report.py#L152) · [DB集計](../../../src/tennis_scene/analytics/db/statistics.py#L624) · [C8の復元照合](../run-i3002-meiji-gt-demo-db/dump_and_verify.sh) |

### 入力の出典と独立した評価

- 無劣化のV6を最良の統合参照として固定する。指標ごとに同一の下流経路で `介入値 − 無劣化値` を出し、独立確認のある項目は無劣化・介入の両方をそれぞれ独立GTへ照合する。粒度と支持数を添える。V6の主な改善対象は人物の追跡・身体配置・ID連結。引き継ぐ球・イベント・校正の絶対精度は別に確認する。2Dの外部・AI注釈、補間・推定2D、三角測量3D、同じ3D由来の幾何量、既存13クラス注釈、人物再構成と `auto_link` は各々の由来を記録する。確認済み `projects.json` のスコア・勝者、人手確認済みの終端・試行、独立映像監査の打者・ID・イベント・2Dは、使える範囲を公開後に台帳化する。3D真値がない部分の再投影誤差は幾何の整合性として示す。 [V6の構成判断](https://github.com/Motoki0705/tennis-lab/issues/2882#issuecomment-7303331624)
- 推定を回すプロセスへ渡すのは、その条件で許した観測、規則、明示した初期スコア・最初のサーバー・A/Bコート端だけとする。確認済みポイント、得点列、真のゲーム境界、独立したGT ID・打者、正解イベントの時刻・意味は評価側で保持する。重要区間へ劣化を配置するために注釈を使う条件は、配置に入れた出典と出力maskだけを別に記録する。`oracle_clip` 境界、固定注釈、固定結果・スコア、GT ID・追加のスコアアンカーを入力に使う比較には、その固定項目を明示する。A/Bが不明な試合・場面は保留理由を残す。
- `source_kind`・producer・版・入力pin・イベントID・coverageと統計採用可否を保存する。人工イベントには元の対応IDを介入ログに持てるが、下流へは当該条件のIDと根拠だけを渡す。粗分類やFPに正解subtype、`in_point`、打者・side、確認確度、勝者を移さない。モデルの推論範囲と観測から判定可能な範囲を区別する。`EventDetectionModule` のRefiner分岐は全フレームをcoverageとし、`predict_scene_result_events()` は欠測位置のイベントにもフラグを返す。観測支持を必要とする枝では根拠を別に検査し、未観測の接触は候補・保留とする。 [コンポーネントのcoverage](../../../src/tennis_scene/pipeline/components/events/event_detection.py#L213) · [モデルの欠測フラグ](../../../src/tasks/ball_refiner_3d/inference/scene.py#L84)
- 評価用の対応付けは推定が完了してから行う。E1の粗分類列は判定範囲で種別が既知の接触を対象にする。E4は予定する最大のシフトで端点を越えない集合を先に決め、同時刻・同種の衝突やcoverage外への移動は適用不能として操作と件数を残す。評価参照のcoverage外に出た予測は正誤未採点。参照coverage内の未検出は、予測側の判定範囲内のFNと予測coverageの欠落に分けて示す。入力契約が未接続の経路は理由付きの `unavailable` で残し、接続した条件で規則が保留した件数や、観測された判定ゼロ件と区別する。
- アダプターを検証する際は、無劣化の往復が同一経路の出力を再現することと、採点専用ラベルを取り除くか入れ替えても推定出力のハッシュが同じことを、小さな合成ケースで確認する。モデルのcoverage外、追加・移動した接触、選手未観測、スコア連鎖停止をそれぞれ含める。

## 伝播の切り分け1〜6

| 切り分け | 固定する入力・比較対照 | 再計算 | Oracle固定、seed・個別のpin |
| --- | --- | --- | --- |
| 1. 2D → 3D | クリップ・画素系、同期、カメラ順、校正、fitの設定、人物を固定。B1〜B3は同じsolverの無劣化再三角測量と比較し、V6公開3Dへの再現差も別に確認する。 | 2Dの採否からfit、視点数・棄却・実現誤差・3D位置と連続性まで。候補枝は候補選択から実行する。 | 校正固定。後段を呼ばない。座標・欠測・外れのseed、カメラ境界、実際に変更したフレーム・マスク、校正・元2D・候補・出力3DのSHA-256を記録。 |
| 2. 3D → 幾何・統計の直接効果 | 3Dだけを変え、V6注釈の時刻・種別・詳細意味・sideとイベントcoverage、独立確認のあるポイント区間・試行・結果・スコアを固定。人物と個人ID対応を両群で共通にする。未確認値は保留したまま。B4/B5はV6の無劣化3D、切り分け1から選ぶ3Dは対応する再三角測量の無劣化3Dを対照とする。 | 3D有効性を反映し、時刻に沿った飛行区間・打点・前後速度・交差・実着地・ライン候補を再抽出。打者推定と個人・ペア帰属、ビン、統計セルを更新する。打者の変化とS4の変化を追跡する。 | 注釈イベント・結果・スコア固定のoracle。C5の比較を利用した固定入力の投影が必要。同じ球のseedと3D成果物を切り分け3と共有し、固定イベント・ポイント・スコア・IDの出典とpinを記録。 |
| 3. 3D → イベント再検出 → ポイント・スコア・統計 | 2と同じ各3D対照、映像内時刻、人物・ID、コート、rule版、試合設定、指標版。主計画は `observed`。 | 球の介入後に `rule_stream()` を再実行し、接触・coverage・動作根拠、S4、打者・帰属、境界・サーブ試行・終端・勝者、P0候補と統計を再計算する。Refinerは任意の別枝で、現行接続で得られるイベント・幾何までを測る。 | 主条件はイベントと結果を推定する。`oracle_clip` を使うなら別診断とし、実行数にも加える。2と同じseed・3D pin、検出器の設定、stream、区間、ledger pin。実測モデルを再実行する場合は重み、device、fps条件、推論seedも固定。 |
| 4. 固定3D → イベントだけ → ポイント・スコア・統計 | 球・人物3D、ID、時刻、規則とP0初期条件を固定。無劣化の注釈から粗分類へ写した列と、詳細注釈列を別々の対照にする。粗分類armの下流は参照のsideや詳細意味を参照せず、詳細armは内容を明示した注釈入力診断とする。 | E1〜E4の列でS4・打者を再計算。粗分類からポイント・P0・統計への伝播には上記のアダプターが必要。既存の詳細注釈診断は `predict_point()` とC5の投影を使い、補強処理がある場合もその条件の球から再計算する。実測予測E5は来歴とcoverageを保った別条件。 | 注釈由来の対照であることを明記。詳細armでクリップ境界を固定する場合は `oracle_clip` と記録し、粗分類armは `observed`。勝者・終端・スコアは採点側。Eのseed、編集前後のstream、操作ログ、coverage、純粋な観測根拠のpinを記録。 |
| 5. ボール × イベント | 4の同一粗分類streamと設定で、無劣化・球のみ・イベントのみ・両方の4条件をそろえる。候補はB5の連続欠測×E1、B4のjitter×E4。予備評価後に有力な組を最大2つ凍結する。 | 4と同じ下流を4条件で走らせ、`両方 − 球のみ − イベントのみ + 無劣化` を同じ単位・キーのスカラー値で出す。支持が変わるセルは分母・coverage・保留・上下限の変化も別に比べる。 | 4条件で同じ固定項目を使う。同じ球劣化と同じイベント編集を各2条件で再利用し、B/Eの乱数系列は独立。4入力と設定のpinをペアで保存する。 |
| 6. 人物・IDの寄与、現行と新方式 | 公開後に必要な場合、球・イベントを固定し、root・関節の観測と `auto_link` の寄与を個別に調べる。共同最適化が完成した時点で、採用した劣化入力、同じ観測・境界情報・規則・試合初期条件・指標版を現行と新方式へ渡す。 | 変更した人物観測から打者・側・ペア・A/B対応、ポイント・スコア・統計を必要に応じて再生する。ルールイベント再計算の有無も両条件でそろえる。方式差は同じ評価器と母集団で採点。 | GT IDや追加アンカーを使う寄与診断はそれぞれ明記。人物軸・時刻・sidecarとmaskを照合し、アブレーションseed、B/Eの介入出力、両実装・設定・推論出力のpinを保存する。 |

切り分け2と3は入口のイベントと下流の固定項目が違う。イベントを介した寄与を追加で推定するときは、同じ球条件・境界・下流設定で、無劣化時のrule接触の時刻と種類を固定したoracleと、検出を再実行する条件を作る。その時点の根拠を当該条件の観測から作る評価用アダプターが使える場合に限り、各枝の無劣化との差を比較する。

### 条件の固定と再現記録

- `manifest.json`、`SHA256SUMS`、品質監査、split一覧、クリップ時刻・FPS・同期とカメラ順、2D観測・校正、assembly・配列、イベントとcoverage、人物・ID sidecar、試合・コートプロファイル、手動参照、指標・ビン・集計版を記録する。公開時のベンチマーク版とSceneResultのschema版は別フィールド。現行 `read_auto_release()` は固定releaseにSceneResult v4/v5を要求し、注釈readerはv5契約を明示して開く。V6のmanifest・中身・実装の互換は公開後の読戻しで確認する。 [Autoの版検査](../../../src/tennis_scene/analytics/ingest/auto.py#L322) · [注釈reader](../../../src/tennis_scene/analytics/ingest/v4_reader.py#L563)
- 各条件の台帳に、入力種別（無劣化、実測予測、人工劣化）、軸・強度・分布・対象区間・介入順、oracle固定項目、適用できた母数と実現誤差、設定JSON・投影後の観測・stream・判定・統計のSHA-256を保存する。ファイルは生バイト、構造化設定はキー順・UTF-8を固定、配列はdtype・shape・軸順を含む固定シリアライズでハッシュする。コード完全HEAD・依存環境・モデルと閾値の版・CPU/GPUの計時も記録する。推定側の入力と採点参照には別のpinを付ける。
- 乱数はC11と同じPCG64を使う案とし、seed候補は `42, 43, 44`（未確定）。固定manifestのソート済みclip IDから通し番号を作り、`SeedSequence` にseed・clip番号・軸と操作の固定番号・視点番号を渡す。共有欠測には視点共通の系列、独立欠測には視点別の系列を使う。偏り・系統ずれはseedで符号や対象を選び、介入単位内で固定する。用量・比較枝には同じ順位や標準乱数を再利用し、固定条件と決定的な実測入力は1回と数える。強度によらず同じ適格集合を凍結し、介入できない層は理由とともに保持する。 [C11のseed割当](../run-i3033-auto-ball-degradation/conditions.py#L83)
- 47/11/11の既存割当を維持する。公開後の予備評価はtrain/valのみで、母集団、層別、照合窓、強度、統計品質の基準を人間と合意してからtestを開く。予備区間のスコアは初期状態から連続する区間、または明示したアンカー付きの診断に限定し、除外クリップを詰めて連鎖させない。凍結後は全69クリップを元時刻順に一度通す各条件で、ポイント・イベントをsplit別に採点し、試合全体のスコア・統計は試合単位として示す。1試合内のクリップを独立試合として扱わない。強度の例は親計画の候補に従う。誤差位置の比較は同程度の実現p90、欠測率またはprecision/recall/F1でtrain/val上の用量を合わせ、testの実現差も公開する。

## 測定指標

| 段階 | 測る量と母集団 |
| --- | --- |
| 2D観測・受理 | 元画素とFHD換算の誤差（各軸の偏り・距離MAE/RMSE/p90）、誤検出・誤候補・外れ値率、観測・採用・補完・未処理率。カメラ別と共有欠測、連続区間長、候補からの初回脱落工程、二視点以上の支持数。元映像で確認した対象球と時刻のある範囲を絶対評価の分母にする。 |
| 3D軌道 | コート座標mの軸別bias・位置MAE/RMSE/p90・外れ値率。全フレームの有効率、参照有効に対する実測・補完込み再現率、片側だけ有効な数、再投影残差、使用視点・棄却理由。サーブ・着地・返球・終端の近傍とサーブから着地・返球までのcoverage、最長欠測、連続区間数。誤差集計には共通支持数を併記する。 |
| イベント | kind別・詳細subtype別・サーブ／ラリー／終端別の一対一TP/FP/FN、precision/recall/F1、符号付き時刻ずれ・絶対誤差（native frameとms）、種類混同行列、過剰接触・近接重複、判定可能範囲と参照coverage外の件数。C5の `match_contacts()` を出発点とし、同クラスの時刻一致とクラス誤認を調べる時刻だけの対応を区別する。 [C5照合](../../../src/tennis_scene/analytics/comparison/inputs.py#L182) |
| 打者・S4幾何 | 打者・team・pair・sideの正解／誤確定／保留と支持数。ライン候補の混同、ビン遷移、打点高・前後球速・通過高・余裕・時刻・実着地位置と深さの誤差と抽出率。ネット接触、ネット面通過、ネット範囲外の交差、真の着地がないケース、欠測で成立しないケースを区別する。 |
| ポイント・スコア | 正解pointとの対応率と未対応・重複・分割・結合、開始・終端時刻誤差、winner・終了原因・サーブ番号／結果・ゲーム境界・得点前後の正解／誤確定／保留。スコア候補の正解包含・候補数・可能状態の幅、最初の連鎖停止箇所、後続中断数、保留理由。`observed` は開始サーブまたは終端時刻で対応し、oracleのclip単位照合と分ける。 [ポイント・スコア比較](../../../src/tennis_scene/analytics/comparison/components.py#L392) |
| 最終統計 | C5の31指標と、使える場合はC8のライン診断を含む32番目の指標を、指標ID・定義版・subject・フィルタ・ビン版で照合。対象IDを安定化し、個人ID対応は採点時に扱う。値、分子・分母、候補・解決・不明・除外理由、`status`、`estimate_kind`、上下限と幅、根拠・出典、片側専用セルを保存する。絶対カウント差、率のpp差、連続量の単位付き差、分布・ビンの変化と支持数を出す。基準値が0の相対差は欠測扱い。 [集計契約](../../../src/tennis_scene/analytics/metrics.py) · [C5セルキー](../../../src/tennis_scene/analytics/comparison/report.py#L19) |

値が共にある集合での誤差に加え、固定した対象全体での算出可能率と母集団の差を出す。`resolved / 事前に固定した対象数` をcoverageとし、exact/reference/boundsの内訳と、分母・欠測・除外の差を併記する。誤確定率は独立採点できる確定のうち誤った件数の割合とし、全対象に対する誤確定数、採点不能な確定数、保留率も提示する。候補しかない場合は正解包含と上下限の幅を使う。条件別の得点率は一意のpointで集計し、ミス率はshot/attempt単位、着地別は観測着地のある母集団とする。母集団が疎な場合や未接続では理由付きの未評価を計上する。

### 予備評価後に人間と合意する統計品質

各行の許容誤差・必要coverage・誤確定率上限は空欄。予備評価後、各指標の母集団、基準にする参照、最小支持数、許容する上下限幅・推定種別、連続量を誤確定とする条件を確定する。対応する独立参照が無い場合は感度の許容と絶対品質の採用判断を別記する。 [現行指標辞書](../../../src/tennis_scene/analytics/metrics.py#L274)

| 統計／特徴 | 許容誤差の単位 | 判定・coverageの単位 | 許容誤差 | 必要coverage | 誤確定率上限 |
| --- | --- | --- | --- | --- | --- |
| `point.played_count` | 件 | 一意point | | | |
| `point.win_rate` | pp | pointの勝者 | | | |
| `serve.point_win_rate` | pp | サーバー・勝者が要るpoint | | | |
| `serve.first_in_rate` | pp | 1stの番号とin/faultが要るpoint | | | |
| `serve.first_point_win_rate` | pp | 有効1stのpoint | | | |
| `serve.second_point_win_rate` | pp | 2ndが必要なpoint（DFを含む） | | | |
| `serve.double_fault_count` | 件 | サービスpointのDF | | | |
| `serve.double_fault_rate` | pp | DFを独立確認できるサービスpoint | | | |
| `serve.ace_count` | 件 | 合法サーブ・無接触・勝点 | | | |
| `serve.ace_rate` | pp | 終端まで採点できるサービスpoint | | | |
| `return.point_win_rate` | pp | 返球側point（相手DFを含む） | | | |
| `return.in_play_rate` | pp | 合法サーブの返球機会 | | | |
| `shot.count` | 件 | 打球と打者・team・pair帰属 | | | |
| `shot.type_share` | pp | 詳細球種と帰属が要る打球 | | | |
| `shot.terminal_error_rate` | pp | 非サーブ打球の直後の結果 | | | |
| `shot.unreturned_point_count` | 件 | pointの返球なしと対応打球 | | | |
| `rally.contact_count` | 打／point | 最終ミスを含む実接触数 | | | |
| `rally.completed_shot_count` | 打／point | 最終ミスを除く打数 | | | |
| `conditional.point_win_rate` | pp | 条件・subjectごとの一意point | | | |
| `game.service_win_rate` | pp | 完了した通常サービスゲーム | | | |
| `game.return_win_rate` | pp | 完了した通常リターンゲーム | | | |
| `score.break_point_conversion_rate` | pp | 返球側のBP機会 | | | |
| `score.break_point_saved_rate` | pp | サービス側のBP機会 | | | |
| `score.game_point_conversion_rate` | pp | ゲームポイント機会 | | | |
| `score.match_point_conversion_rate` | pp | マッチポイント機会 | | | |
| `point.terminal_cause_count` | 件／原因 | 排他的なpoint終了原因 | | | |
| `point.forced_error_count` | 件 | 確認済みFEのpoint | | | |
| `point.unforced_error_count` | 件 | 確認済みUEのpoint | | | |
| `conditional.shot_error_rate` | pp | ビン内の打球・サーブ試行 | | | |
| `conditional.landing_out_rate` | pp | 観測着地と確定結果が要る打球 | | | |
| `conditional.landing_point_win_rate` | pp | 観測着地ビンごとの一意point | | | |
| `conditional.landing_geometry_out_rate`（C8診断） | pp | 幾何からライン候補を出せる観測着地 | | | |
| 打点高 | m・ビン | 球の位置を出せる打球 | | | |
| 接触前の球速 | m/s | 直前に連続飛行のある打球 | | | |
| 接触後の球速 | m/s | 直後に連続飛行のある打球 | | | |
| ネット通過高 | m | ネット面の主交差 | | | |
| ネット通過余裕 | m | ネット範囲内の交差とネット形状 | | | |
| ネット通過時刻 | frame・ms | 時刻を求められる主交差 | | | |
| 着地深さ | m・ビン | 実着地と対応打球 | | | |
| 着地コース・レーン | 分類誤り率・ビンごとのpp | 実着地が観測された打球 | | | |
| 個人・ペアへの帰属 | 件・分類誤り率 | 対応関係を独立確認した打球・point | | | |

合意した基準に対し、実現した入力誤差量と統計の誤差・coverage・誤確定の感度曲線を作る。複数seed・層の支持を付け、入力のp90、欠測・連続性、precision/recall、局在誤差の組で条件を満たした測定領域を示す。増幅・吸収・崩れ方は中間の伝播行列と代表例で裏付ける。境界を測れていない場合はその範囲を明記し、単調な反応や全指標共通の必要精度は仮定しない。情報の損失は、観測・状態・根拠の被覆と統計の可用性で評価する。

## 条件数と計算費用の見積もり

以下は予算を立てるための**未確定の条件数**。確率的な介入は2強度×3 seed、無劣化対照は対応する経路ごとに1回。各条件は69クリップを処理し、スコアは試合時系列で1回、統計は集計単位ごとに同じ経路で1組生成する。1〜4の一因子比較を先に行い、5の組合せは予備評価で絞る。

| 切り分け | 69クリップ一式の内訳 | 回数 |
| --- | --- | ---: |
| 1 | B1の独立ノイズ・系統偏りで12、B2の独立・連続・視点単位・視点間相関で24、B3の採用点置換・欠測時の誤点追加で12、無劣化fit 1 | 49 |
| 2 | B4の独立jitter・相関jitter・偏りで18、B5のランダム・連続・サーブ・返球・終端近傍で30、無劣化3D 1。B1/B2/B3から各1設定×3 seedで9、無劣化fit由来3D 1 | 59 |
| 3 | 2と同じ59の入力3DをV3 ruleで再生する。球の劣化とfitは2と共有する | 59 |
| 4 | E1のランダム・重要区間で12、E2のランダム・実測位置分布・近接重複で18、E3の粗分類・詳細意味で12、E4の系統ずれ・イベント別jitterで12、粗分類と詳細注釈の無劣化列が各1 | 56 |
| 5 | 有力な最大2組×3 seed×4条件。同一入力・同一固定条件の結果が既にあれば再利用できる | 24 |
| 合計 | 1〜5の延べ247条件、17,043クリップ再生。統計まで進む計画は198条件。4・5のポイントとスコアの見積もりはアダプターが使える場合 | 247 |

別枠は、B3の実測候補＋同じsolverの対照で2条件、E5の固定済み実測streamで1条件、6の人物側の無劣化・root/関節・ID寄与の例で計3条件。人物の3条件はC8単価の統計生成分で約53〜75秒、人物の派生行を作る時間は別途計時する。6の新旧比較は、凍結した `K` 条件×2方式で、同じ条件の現行出力を再利用できる場合は新方式の `K` 回を追加する。急変域の詳細条件やoracle境界の再生も別に計上する。実測予測が無い場合、E2の実測分布を使う枝は保留し、247から6条件を引く。

| 工程 | 既存の実行記録からの換算 | 69クリップでの目安 |
| --- | --- | --- |
| 固定2D → 3DのCPU | 外部ボールの同系統fitでは69本46,228フレーム。記録CSVの `publish_seconds − prepare_seconds − stage_seconds − export_seconds` の全行合計が約80.14秒（実装で計時区間を照合）。全公開ジョブの1,132.18秒にはI/O等も含まれる。 [外部ボール69本の記録](../run-meiji-external-ball-20261124/README.md) · [計時CSV](../run-meiji-external-ball-20261124/clips.csv) · [当時の計時実装](https://github.com/Motoki0705/tennis-lab/blob/5f447e4b851ce015feee05ea6121c5e479d39387/src/tennis_scene/pipeline/imports/external_ball_update.py#L441) | 49回×80.14秒で **約65分**。同じフレーム数と等重みfitのCPU工程のみ。 |
| ポイント再生・採点のCPU | C11の58本×116条件を44.115秒、GPU 0秒で実行。`44.115 × 69 / (58 × 116)` は一式約0.45秒。 [C11実行証拠](../run-i3033-auto-ball-degradation/execution.json) | 198回で **約1.5分**。C11相当のポイント再生までの参考値。詳細状態やP0を含めた時間は予備評価で測る。 |
| 統計集計・保存のCPU | C8の取込済み69クリップの1スナップショット生成が17.66〜25.04秒。C5の取込済み4スコープの比較は83.87〜90.36秒、空DBからの再現は489.50〜553.32秒。 [C8の計時](../run-i3002-meiji-gt-demo-db/README.md) · [C5の計時](../run-i2939-meiji-analytics-comparison/README.md#再現) | 198回で **約58〜83分**（一式1スナップショット換算）。C5空DBの時間は初回準備の参考値で、各条件の取込・スコア・新しい派生行の生成時間は未計測。 |
| 保存済み候補の追加CPU | C9の段階診断は58本で311.832秒。C10の候補5条件と対照の評価プロセスは58本で656.77秒、C7の11軌道のCPU比較は1,154.55秒。いずれも追加GPU 0秒。 [C9計時](../run-i3021-ball3d-stage-diagnosis/README.md) · [C10計時](../run-i3029-ball-acceptance-multiview/README.md) · [C7計時](../run-i2992-auto-ball-coverage/README.md#時刻照合の修正後の再実行) | 段階診断を一式行うなら約6.2分 (`311.832 × 69/58`)。候補枝2条件はC10を `656.77 / 5 × 69/58` とした参考単価で約5.2分。工程が違うため等重みfitの単価と合算しない。 |
| GPU | 固定観測・予測を読めるCPU計画は **追加GPU 0時間**。参考にC7のi935は4視点116,711フレームで検出・選択5,703.0秒、GPU half枠5,908.6秒。 [C7全長検出の計時](../run-i2992-auto-ball-coverage/README.md#全長チャンクの検出) | キャッシュが揃わず、同じ検出器で過去と同じ46,228フレーム相当の69本を1回推論する想定では約37.6分（half枠占有約39.0分）。実際のV6フレーム数・デコード・GPUで再見積もりする。Refinerイベント推論単独のGPU計時は確認できず、固定出力を優先し、追加推論が必要なら機種と工程を固定した予備計時で予算化する。 |

247条件のCPU工程の合計は直列換算で **約2.1〜2.5時間**。固定2Dのfit、C11相当の再生、C8相当の統計生成を足した目安で、初回の入出力・V6互換の検証・アダプター開発・条件別の追加取込や永続化・追加枝は別費用。V6公開後はまず小さなtrain/valの往復で所要を工程別に記録し、入力条件を共有できる範囲を確かめて見積もりを更新する。
