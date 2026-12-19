# DB由来のQAと拡張候補

[調査の概要](README.md) · [既存12種](#既存の12種) · [事実台帳](#事実台帳) · [作業版との重複](#作業版との重複) · [表1　拡張候補](#拡張候補) · [表2　品質監査](#品質監査) · [表3　件数と内訳](#件数と内訳) · [保存先](#保存先)

**実測**　#3668 の12種は、設計時1,956問、PR記録のv1で2,015問、混合SFTの固定v2で1,993問、#3714再計測のv3で1,894問。いずれも明治4カメラの1試合。以下では版と分母を併記する。
#3714 再計測の `reviewed_sequence` は train 4,876・val 1,275件を教師として読み出せた。実際の v3 QA は train 1,494・val 400問で、採用根拠は全問 `confirmed`。独立参照との不一致は train 1/201、val 0/75だった。

**推論**　拡張候補24種のうち、11種を採用案、10種を条件付き、3種を見送りとした。#4759 の実装済み5種を再利用し、新規の比較では接触・着弾の時刻定位、着地点の区分、ラリーの順序を優先する案。 「採用」は実験に入れる提案を指す。モデルでの効果は未検証。#4759に関する結果・例・条件はすべて他の担当の作業中の版からの引用。

## 既存の12種

**#3668の設計から#3808 reviewed v3まで**。現状の集計にはreviewed v3を使う。[混合SFTとRLの実測](training-strategy.md#テニス実測)に使ったのは固定v2。

件数は **train / val**。窓の記述は現行v3。全種で同期2〜4視点を使う。2視点は別動画、3視点は横連結、4視点は2×2。`打` は打球接触、`着` は最初のバウンド、`終` はポイント終端を指す。独立照合欄は #3754 の台帳移行時の v3 で、`—` は照合0件。後続の #3808 再計測とは区別した。

| QA種類 | 教師の作り方と根拠 | 映像窓・抽出設定（fps） | #3668設計 | PR保存v1 | SFT固定v2 | 再計測v3 | 独立照合 train / val |
|---|---|---|---:|---:|---:|---:|---|
| E01 `contact_classification` | 指定接触の `ball_events.kind/subtype` をA1形式にする。v3は採用・`certain`・対象ポイント内を要求 | 接触±1秒、8 fps | 412/109 | 412/109 | 412/109 | 396/104 | — / — |
| E02 `same_player_pair_comparison` | 同じ側の連続2打で `shot_hitter` を有効区間内の `player_identity` に結び、同一／ペアを返す。サーブで組をリセット | 1打目−0.5秒〜2打目＋0.5秒、各打点±0.5秒は4／背景1 fps | 103/32 | 121/39 | 107/32 | 89/26 | — / 26/26 |
| E03 `net_zone_player_count` | 同一時刻・入力の `player_position_samples.zone` が4スロット揃った打点で、ネットとサービスラインの間を数える | 打±0.5秒、4 fps | 200/55 | 200/55 | 200/55 | 192/54 | — / — |
| E04 `shot_course` | `landing_course` と `first_bounce` を照合し、クロス／ストレートを返す | 打−0.3秒〜着＋0.3秒、6 fps | 140/38 | 140/38 | 140/38 | 133/38 | — / — |
| E05 `landing_line_call` | 観測着弾の `landing_result` を採用し、イン／アウト方向を答える | 打−0.2秒〜着＋0.5秒、着±0.35秒は8／背景4 fps | 136/33 | 136/33 | 136/33 | 134/33 | 107/107 / 26/26 |
| E06 `shot_to_bounce_duration` | 観測 `first_bounce.time_s` から打球時刻を引く。秒の許容差±0.125 | 打−0.3秒〜着＋0.3秒、8 fps | 151/40 | 151/40 | 151/40 | 143/38 | — / — |
| E07 `net_split_time_comparison` | 観測した主 `net_crossing_time` が打と着の間にある場合、前半と後半を比較。差が0.125秒以内なら同程度 | 打−0.2秒〜着＋0.3秒、8 fps | 147/38 | 148/39 | 148/39 | 140/37 | — / — |
| E08 `bounce_within_fixed_window` | 観測 `first_bounce` を表示窓末尾と比較し、窓内／窓後を返す。窓末尾から±0.125秒の例を除外 | 打−0.25秒〜打＋0.75秒、8 fps | 90/26 | 94/27 | 94/27 | 86/25 | — / — |
| E09 `interval_shot_count` | 最後のサーブから最後の打球まで `contact_kind=shot` を数える。2打以上、`event_streams.coverage` が連続、未確定接触をまたがない | 初打−0.5秒〜末打＋0.5秒、2 fps、最大32フレーム | 43/11 | 47/10 | 47/10 | 34/7 | — / — |
| E10 `serve_result` | `serve_result` と採用根拠を使い、イン／フォルト／レットを返す。返球が根拠のときは映像窓に含める | サーブ−0.5秒〜根拠末尾＋1秒、サーブ〜根拠末尾6／背景2 fps | 52/14 | 52/15 | 52/15 | 57/16 | 41/41 / 9/9 |
| E11 `point_terminal_cause` | 確定 `terminal_cause` を語彙へ写す。終端時刻が欠けた例は表示上クリップ末尾に置く | 決着打−1.5秒〜終＋2.5秒、決着打〜終＋0.5秒は6／背景2 fps | 33/8 | 41/10 | 41/10 | 43/11 | 1/1 / — |
| E12 `point_winner_side` | `point_winner` と `point_server_team` のA/Bを照合し、サーブ側／レシーブ側を返す | ポイント開始〜終＋4秒、冒頭・決着・反応4／背景1 fps、最大32フレーム | 36/9 | 47/11 | 46/11 | 47/11 | 34/34 / 5/5 |
| **合計** | | | **1,543/413** | **1,589/426** | **1,574/419** | **1,494/400** | **183/183 / 66/66** |

- **各行の実装根拠。** E01–03 は `questions.py` の接触・位置・打者ペア処理。E04–08 は `geometry` と固定窓の分岐。E09–12 はサーブ・ラリー・ポイント結果処理。非一様抽出では窓全体の背景フレームに高密度区間と対象フレームを加え、重複を除いて上限まで間引く。表のfpsは抽出の設定値で、最終フレーム列の間隔は一定とは限らない。E11・E12 の延長は次クリップ開始の2秒手前で制限する。 [接触・位置](../../../src/tasks/event_vlm/db_qa/questions.py#L304) · [着弾・ネット](../../../src/tasks/event_vlm/db_qa/questions.py#L396) · [サーブ・ラリー](../../../src/tasks/event_vlm/db_qa/questions.py#L532) · [ポイント結果](../../../src/tasks/event_vlm/db_qa/questions.py#L733) · [全12種の抽出設定](../../../src/tasks/event_vlm/db_qa/video_design.py#L61) · [抽出処理](../../../src/tasks/event_vlm/db_qa/video_design.py#L311)
- **E12の反応区間。** [冒頭・決着・反応の3区間](../../../src/tasks/event_vlm/db_qa/questions.py#L793)はいずれも高密度区間で、[4 fps、背景1 fps、最大32フレーム](../../../src/tasks/event_vlm/db_qa/video_design.py#L254)を適用する。[既存README](../../../src/tasks/event_vlm/db_qa/README.md#全-12-種-qa-の個別動画入力設計)の「リアクション 2 fps」は実装と異なる。
- **保存物との照合。** reviewed v3（[保存3](#保存先)）の窓・対象フレームを固定して抽出し直し、12種1,894問の `sample_frames` がすべて一致した。例えば `train.jsonl` 96行目のE12は原映像約59.94 fps、終端f252。終端1秒後からの反応区間にはf312、327、342、357と15フレーム間隔の列があり、背景のf337も含む。
- **生成物。** v1・v2 の `train.jsonl`、`val.jsonl`、`train_balanced.jsonl`、`sampling_report.json`、`manifest.json` とスナップショットが #3668 の出力先にある。混合SFT条件の v2 再現版は均衡化1,698行・ユニーク1,116問。#3754 の移行時点は1,892問、#3808 再計測は1,894問。監査には出典別の独立照合、変更設問一覧、不一致の実例、再現ハッシュがある。 [#3668設計時コメント](https://github.com/Motoki0705/tennis-lab/issues/3668#issuecomment-7450676235) · [PR #3695](https://github.com/Motoki0705/tennis-lab/pull/3695) · v1/v2保存先（保存1） · 混合SFT条件v2のサンプリング報告（保存2） · v3保存先（保存3） · [移行監査 `run-i3754-meiji-v6-ledger-qa`](../../runs/run-i3754-meiji-v6-ledger-qa/README.md)
- **実データ由来の例。** 明治 `meiji_4cam/video_000/clip_032`、ポイント `point@973.669602-981.202038`。v3 valの285行目は「f217の打球の最初のバウンドは表示窓内か」→ `after_window`。根拠は `ball_events/460/kind/contact_kind` と `shot_geometry_features/168/first_bounce_time_s/first_bounce`。同ポイントの286行目はf135の接触→ `shot/serve_overhead`。 v3 val.jsonl（保存4）

## 事実台帳

**#3714の確定・保留と読み出し条件**

- `confirmed` は解決済みの `value`。`held` は保留理由、候補集合、第一予測または予測欠落理由を持つ。候補には値・出典・任意のスコアとマージンが付き、保留の伝播は `blocking_dependencies` で追える。対象外は `not_applicable`。種類は、接触の種別・細分類・側、打者と選手ID、ペアとA/B、最初のバウンド・着弾結果・レーン・深さ・コース、ネット通過時刻、選手ゾーン、打点ゾーン・高さ・速度、打球結果、サーブ番号・結果・再試行の争い、ポイント対応・サーバー・勝者・終了原因・前後スコア。 [台帳の型一覧](../../../src/tennis_scene/analytics/facts/contracts.py#L15) · [確定・保留・候補の仕様](../../../src/tennis_scene/analytics/README.md#fact-ledger)
- 独立参照のある train を「事実種×保留理由×予測出典」で集計。照合0件は判定なし、1〜9件は `estimate`。10件以上では一致率90%以上なら `relax`、70%未満なら `reject`、その間は `estimate`。`strict` は確定、`teacher` は確定と `relax`、`practical` はさらに推定を読める。初回の保留予測の独立照合は reviewed 42/72・24/33、Auto 371/441・100/112。Auto の train では接触 `probable` が350/354、前後スコアは6/32・3/31。出典別の採否が必要な差だった。 [`policy.py`](../../../src/tennis_scene/analytics/facts/policy.py#L28) · [`readings.py`](../../../src/tennis_scene/analytics/facts/readings.py#L30) · [`run-i3718-meiji-v6-fact-hold-audit`](../../nodes/tennis_scene/000204-run-i3718-meiji-v6-fact-hold-audit.md)
- 再計測でクリップ内の勝者確定は注釈付き構成29→43/58、Auto 30→31/58。照合した勝者の誤り0。打点ゾーンの保留は49.7%→14.5%、親Issueの着弾深さ指標は31%→13.3%。ライン参照173件の確定は162→161件、誤り0。ペアの短い欠落を接続し保留165→93行。終了時点の未達は勝者43/目標44点と着弾の目標。 [`run-i3808-meiji-v6-remeasurement`](../../runs/run-i3808-meiji-v6-remeasurement/measured/report.md) · [`run-i3801-meiji-v6-court-pair-gaps`](../../runs/run-i3801-meiji-v6-court-pair-gaps/README.md) · [#3714完了条件の照合](https://github.com/Motoki0705/tennis-lab/issues/3714#issuecomment-7500187321) · [終了判断](https://github.com/Motoki0705/tennis-lab/issues/3714#issuecomment-7506104946) · [PR #3833のレビュー](https://github.com/Motoki0705/tennis-lab/pull/3833#issuecomment-7499616787) · [PR #3834](https://github.com/Motoki0705/tennis-lab/pull/3834)
- 既存の一回限りの test 採点では、厳格の誤りは reviewed 0/236、Auto 0/217。教師読み出しでは2/241、2/298で、両構成とも `relax` した同一ポイントの前後スコアが誤り。Autoの接触種別を `relax` した群は69/69。以下の教師件数は台帳の採用数で、独立照合済みの件数は上記の分母。 [`run-i3714-meiji-v6-test-scoring`](../../nodes/tennis_scene/000218-run-i3714-meiji-v6-test-scoring.md) · [#3714 testの記録](https://github.com/Motoki0705/tennis-lab/issues/3714#issuecomment-7505684794) · [PR #3921](https://github.com/Motoki0705/tennis-lab/pull/3921)

| #3808再計測の構成 | `strict` train / val | `teacher` train / val | `practical` train / val | QA train / val | QA不一致 / 独立照合 train / val |
|---|---:|---:|---:|---:|---:|
| `reviewed_sequence` | 4,850/1,270 | **4,876/1,275** | 5,205/1,364 | **1,494/400** | 1/201、0/75 |
| `annotated_sequence` | 4,751/1,248 | 4,777/1,253 | 5,031/1,318 | 1,494/400 | 1/201、0/75 |
| `auto` | 2,575/686 | 3,090/831 | 3,178/851 | 807/224 | 2/158、1/41 |

- `clip_026` の100フレーム目の試行は返球由来の `in` とS4の `out_long` が不一致。852フレーム目の2本目はサービスコートの左右不明で勝者を保留した別事象。発表で具体例に使う場合は、時刻を分けて示し、映像上の裁定を未検証とする。 [#3808の実例記録](../../runs/run-i3808-meiji-v6-remeasurement/README.md#照合の結果)

## 作業版との重複

**#4759 の作業 branch（未公開、コミット `323199ce6`）** は他の担当の作業中の版。以下の仕様・契約は同版の `src/tasks/event_vlm/db_qa/README.md`、`expanded.py`、`scene_evidence.py` を出典とする。公開後に該当箇所へのリンクを更新する。

C08（N2）の教師を取る時刻は `scene_evidence.py` 184〜195行、映像の抽出頻度は `expanded.py` 158行に従う。[保存5](#保存先)に記録されたハッシュと `v4-r3` の保存物を照合した。N2の設問（`train.jsonl` 96問・`val.jsonl` 24問）では、打点（`contact`）と骨盤位置（`player_position`）の根拠フレームが全120問で一致した。

保存済み `v4-r3` に新規5種がある。軌道選択は train 612行・val 164行で、元の打球は153・41件。抜き取り100問の判定欄は全件空欄だった。

`v4-r3` は旧 E01、E03、E05、E06、E07、E09、E10 と、新規 N1〜N5 の計12種。旧 E02、E04、E08、E11、E12 は合意で保留。新規5種は表1のC15・C08・C07・C19・C16に順に対応する。件数は[表3](#件数と内訳)を参照。N4 は元打球1件につき2窓×候補順2通り。`independent_evaluation=false`、同一ポイント・物理フレームの分割間重複は報告上0。 [#4759 合意v1](https://github.com/Motoki0705/tennis-lab/issues/4759) · 作業版 `expanded.py` · v4-r3報告（保存5）

## 拡張候補

**表1　拡張候補24種（推論）**

映像欄の fps はモデルに提示する映像の抽出頻度を示す。C08（N2）の骨盤位置は打点と同一フレームから取得し、表示用の映像は8 fpsで抽出する。表示窓と許容差は**提案値**で、#4759 の N1〜N5 は保存版の条件を書いた。`確定事実のみ` は確定した単一属性や整合済み観測を教師にするもの、`決定的に生成` は採用済み観測から比較・計数・対を組み立てるもの。DB列と台帳項目の根拠記号は表の直後に記載した。

| QA種類 | 質問例と正解例（実データ由来 / 模式例 を明記） | 根拠となる事実（DBの表・列 / 台帳の項目） | 教師の生成可否（決定的に生成 / 確定事実のみ / 保留込み / LLM合成が必要 / 人手が必要） | 必要な映像（クリップ長・fps・視点・単/多視点） | 難易度（推定の根拠つき） | 時刻（要求する時間精度） | 因果（因果推論を要するか） | 監査（自動検査・抜き取り人手監査・映像なし/フレーム順入替の近道検査） | 採否条件（採用 / 条件付き / 見送り と理由） | 既存の12種・#4759 との重複 |
|---|---|---|---|---|---|---|---|---|---|---|
| C01 接触時刻の定位 | 模式例「最初にラケットが球に触れるのは何秒？」→0.64秒 | A `ball_events.frame,time_s,frame_uncertainty`。reviewed v3のE01で `contact_kind` が `shot` と確定したものに限る | 確定事実のみ。上限はtrain 209件・val 59件。視認性監査後の採用数は未測定 | 1.8秒・16 fps・打者と球が見える単視点 | 中。接触は1〜数フレーム | ±0.125秒 | なし | 接触が一意、窓内、窓位置をずらした映像なし対照 | 採用。質問に正解時刻を入れず、正解に依らない固定の時間格子で抽出する。正解フレームは追加しない | E01の時刻と回答を入れ替える。N1/N5は打点を提示 |
| C02 最初の着弾時刻の定位 | 模式例「最初に接地した時刻は？」→1.18秒 | A/B `shot_geometry_features.first_bounce_frame,first_bounce_time_s`、`first_bounce` | 確定事実のみ | 2.5秒・16 fps・着地点が見える単視点 | 中。接地前後の軌道が必要 | ±0.125秒 | なし | 直接観測と前後順、固定長、映像なし・逆順 | 採用。打点と接地の両方が見え、正解に依らない固定の時間格子で抽出した例。正解フレームは追加しない | E06/E08と同じ事実、絶対時刻の出力は別 |
| C03 ネット面通過時刻 | 模式例「球がネット面を横切った時刻は？」→0.82秒 | C `net_plane_crossings.is_primary,fractional_frame,time_s,crossing_in_net_span`、`net_crossing_time` | 確定事実のみ | 2秒・16 fps・ネット沿い＋全景の同期2視点 | 高。ネット面と画像上の重なりの区別が必要 | ±0.125秒 | なし | 主通過・ネット幅内・視点再投影、逆順 | 条件付き。通過を見分けられる窓のみ | E07は前後時間の比較 |
| C04 着弾レーン | 模式例「打者から見た最初の着地は左・中央・右のどこ？」→右 | B `shot_geometry_features.bins_json/landing_lane`、`landing_lane` | 確定事実のみ | 2.5秒・8 fps・打者側後方の単視点 | 中。打者基準への向き変換 | ±0.25秒で対象着弾を同定 | なし | コート向き、境界除外、映像なし・左右反転 | 採用。向きと左右の定義を固定 | E04は打点と着地の相対コース |
| C05 着弾深さの区分 | 模式例「相手側ベースラインから内側に何mの帯に落ちた？」→`2-4m` | B `shot_geometry_features.landing_depth_m,bins_json/landing_depth`、`landing_depth` | 確定事実のみ | 2.5秒・8 fps・サイドまたは斜めの単視点 | 中。奥行きとラインの可視性が必要 | ±0.25秒で着弾同定 | なし | 帯境界・コート規格、映像なし・着地の目視 | 採用。誤差区間が同一帯に収まる | N3は2打の比較 |
| C06 着弾位置の座標 | 模式例「最初の着地のコート座標は？」→(2.1, 8.3) m | B `shot_geometry_features.first_bounce_x_m,first_bounce_y_m,quality_json`、`first_bounce` | 確定事実のみ | 2.5秒・12 fps・後方＋側方の同期2視点 | 高。共通座標と奥行きの復元 | ±0.125秒で着弾同定 | なし | 再投影、座標の原点と向き、目視オーバーレイ | 条件付き。座標採点を追加し誤差幅を固定 | E04/E05/N3の幾何を再利用 |
| C07 連続2打の深さ比較 | **実データ由来** `meiji_4cam/video_000/clip_001`、`video_000/clip_001:event/e001`、v4-r3 train 57行目「どちらが深い？」→`second` | B `first_bounce_y_m,landing_depth_m` とAの連続打 | 決定的に生成 | 4秒・8 fps・着地が見える同期2〜4視点 | 高。2打と各着地の対応づけ | 4イベントの順序。深さ差≥0.75 m | なし | 連続性・相手側・距離差、順序反転で答え反転 | 採用。N3を再利用 | **N3と同一** |
| C08 打者のベースライン内外 | **実データ由来** `meiji_4cam/video_000/clip_000`、`video_000/clip_000:event/e001`、v4-r3 train 2行目「打者の骨盤は自陣ベースラインの内側か後方か？」→`inside` | D `player_position_samples.y,local_track_id,quality_json`、`shot_hitter`、`SceneResult.player_position` | 確定事実のみ | 1.2秒・表示8 fps・打者とラインが明瞭な同期2〜4視点 | 中。打者の対応と前後位置 | 打点と同一フレームの骨盤位置を教師にする | なし | トラックとフレームの一致、位置の観測・有効性を確認。境界±0.5 mは保留 | 採用。N2の骨盤位置を再利用 | **N2と同一**。足元の位置・距離は別教師 |
| C09 同一選手の前後移動 | 模式例「印を付けた2打間に選手はネットへ近づいた？」→近づいた | D `player_position_samples.frame,y,local_track_id,quality_json`、`player_identity` | 確定事実のみ | 2〜5秒・8 fps・ベースライン＋ネットが入る同期2視点 | 高。遮蔽中も同一選手を追う | 両アンカー±0.125秒 | なし | 同一ID・両端valid、逆順で増減反転 | 条件付き。ID交換と小移動を除外 | E02の同一性とN2の位置を再利用 |
| C10 ダブルスの前後陣形 | 模式例「サーブ時、受け手側は1人が前で1人が後ろ？」→はい | D `player_position_samples.slot,side,zone,phase`、`court_pair` | 確定事実のみ | 1.2秒・8 fps・4人が見える同期2視点 | 中。ペア帰属と閾値の両方が必要 | サーブ接触±0.125秒 | なし | 同じ入力の4スロット・ペア一致、視点順を替えて不変 | 条件付き。陣形語彙と同時刻条件を固定 | E03は両側を合計。#4759で保留候補 |
| C11 打球順序 | 模式例「サーブ後、フォアとバックはどちらが先に出た？」→バックが先 | A `ball_events.frame,subtype`、`event_streams.coverage` | 決定的に生成 | 3〜6秒・12 fps・両打者が映る単視点 | 中〜高。2打の細分類と順序の両方が必要 | 順序。時刻不確かさの区間が非交差 | なし | 同じラリーで問いの向きを反転し、対の両方の正答を確認 | 学習に採用。両方の打球を識別できる例に限る。val少数の間は参考評価 | E09の打球をE01の細分類と照合。フォア先11/3、バック先3/0（train / val） |
| C12 ラリーの打球間所要時間 | 模式例「成立サーブの接触から最後の打球まで何秒？」→4.8秒 | A `ball_events.frame,time_s`、`event_streams.coverage`、E `serve_result` | 決定的に生成 | 4〜12秒・8 fps・全景の単視点 | 中。終端の誤採択と長窓が難所 | ±0.25秒 | なし | カバレッジ連続、表示長を固定、窓長のみ対照 | 採用。サーブと最後の打球の視認を要求 | E09の事実を再利用。E06は単一打球の飛行時間 |
| C13 第1／第2サーブ | 模式例「いま打ったサーブは何本目？」→2本目 | E `serve_attempts.serve_number,result`、`point_outcome_gt_serve_attempts`、`serve_number` | 確定事実のみ | 5〜15秒・8 fps・前試行と指定打が映る単視点 | 高。1本目の結果とレット規則が必要 | 試行順。各アンカー±0.25秒 | なし。規則による系列判定 | 番号、前試行、窓内根拠、映像なし・前試行を除いた対照 | 条件付き。前試行を検証できる例、1本目定数を併記 | E10は単発の結果。#3668で単発映像の番号問題を除外 |
| C14 レット後の再試行 | 模式例「レット直後のサーブで番号は変わった？」→同じ第1サーブ | E 両サーブ表の `attempt_index,replay_index,result,serve_number` | 確定事実のみ | 5〜15秒・8 fps・レットと再試行が映る単視点 | 高。ネット接触・再試行・規則の対応 | 試行順、各アンカー±0.25秒 | なし。規則による系列判定 | 両出典一致、ネットと着地を目視、前試行を除いた対照 | 条件付き。台帳の `serve_replay_index` は競合記録のため、確認済み試行列を使う | E10にレットあり。再試行との関係は追加 |
| C15 トス頂点から打点まで | **実データ由来** `meiji_4cam/video_000/clip_000`、`video_000/clip_000:event/e001`、v4-r3 train 16行目「トス頂点から打点まで何秒？」（問いの要旨）→0.484秒 | Aのサーブ接触＋G `SceneResult.ball_3d,ball_3d_valid,ball_vis` と直接観測 | 決定的に生成 | 2秒・15 fps・球とサーバーの同期2〜4視点 | 高。頂点の前後に十分な観測が必要 | ±0.067秒 | なし | 上昇・下降、頂点前後と打点の直接観測、トスだけ除いた対照 | 採用。N1の根拠と窓を再利用。少数・定数ベースラインを表示 | **N1と同一** |
| C16 打点の高さ | **実データ由来** `meiji_4cam/video_000/clip_000`、`video_000/clip_000:event/e001`、v4-r3 train 7行目「f225の打点の高さは？」（問いの要旨）→`high`（2 m超） | B `shot_geometry_features.contact_height_m,contact_frame_uncertainty`、`contact_height`、Gの3D球 | 確定事実のみ | 1.5秒・8 fps・接触姿勢と球の同期2〜4視点 | 中〜高。カメラの高さと打点時刻が影響 | 打点の誤差範囲全体で同じ高さ区分 | なし | 区分境界5 cmガード、誤差範囲全フレーム、目視 | 採用。N5を再利用 | **N5と同一** |
| C17 ネット上の通過高さ | 模式例「球の下端はネット上端から30 cm以上離れた？」→はい | C `net_plane_crossings.net_clearance_bottom_m,net_height_m,fit_error_m,source_kind` | 確定事実のみ | 2秒・20 fps・ネット沿い＋側方の同期2視点 | 高。数十cm差と補間誤差 | 通過時刻±0.10秒 | なし | プロファイル版、幅内、誤差帯と閾値、目視投影 | 条件付き。誤差帯が境界をまたぐ例を保留 | E07は時刻。#4759で保留候補 |
| C18 2打の初速比較 | 模式例「打球直後、速いのは1打目か2打目か？」→1打目 | B `outgoing_speed_mps,speed_window_frames,speed_method,quality_json`、`outgoing_speed` | 確定事実のみ | 3〜6秒・20 fps・同じ校正の同期2視点 | 高。単眼の見かけの速度と奥行きの交絡 | 同一定義の打点直後窓 | なし | 速度法同一・誤差の区間非重複、順序反転と静止画対照 | 条件付き。速度差の独立監査が必要 | E06は飛行時間。#4759で保留候補 |
| C19 3D軌道候補の映像整合 | **実データ由来** `meiji_4cam/video_000/clip_000`、`video_000/clip_000:event/e001`、v4-r3 train 3行目「映像と合う軌道はどちら？」（問いの要旨）→候補 `a` | Aの打球ID、Gの校正・直接2D観測、投影残差 | 決定的に生成 | 1秒・12 fps・単視点＋2候補の投影。教師生成は多視点 | 高。時間同期と投影の空間差が必要 | 同じ4表示時刻、窓シフト4/7/10原画フレーム | なし | 候補順反転、映像なし上限50%、両候補不一致も検査 | 採用。N4を再利用、対と元打球を計数 | **N4と同一** |
| C20 終了原因と映像根拠 | 模式例「なぜ終わった？根拠の時刻も」→1.40秒に決着打がネットに掛かった | F `point_outcome_gt_labels.terminal_cause,deciding_contact_event_id,terminal_event_id,terminal_frame,rationale,label_source_kind`、A/C | 人手が必要 | 3〜7秒・12 fps・打者＋終端が映る同期2視点 | 高。打球・終端・規則の対応を確認 | ±0.125秒。終端が見えること | あり。観測から規則上の終了理由へ結ぶ | 高信頼人手参照、根拠時刻の目視、終端を抜いた対照 | 条件付き。見える根拠があるネット・明瞭なアウト等から | E11に根拠と時刻を追加。#4759ではE11保留 |
| C21 得点状態の読み取り | 模式例「プレー前の得点は？」→3対2 | F `points.score_before_json,score_after_json`。**要追加データ**として表示盤または連続した得点映像 | 人手が必要 | 2〜5秒・4 fps・表示盤が読める単視点、または連続記録 | 表示盤ありは低、ラリー単体では情報が足りない | 更新前後を識別 | なし | 台帳と表示盤の同期照合、表示盤を隠した対照 | 見送り。ラリー映像の得点可視性を未検証 | E12の勝者とは別。`relax` スコアに既知の誤り |
| C22 回転方向・回転量 | 模式例「この打球の回転は？」→トップスピン | Aの `subtype` は打法。**要追加データ**として回転を測る注釈または計測 | 人手が必要 | 打点前後1〜2秒・球の模様を解像できる高速撮影、同期複数視点 | 高。軌道とスイングのみでは真値を決めにくい | 打点からの時刻同期。fpsの必要条件は要計測 | なし | 独立計測との照合、同じ打法で回転が異なる対 | 見送り。回転の正解列・教師計測が未検証 | E01は打法分類。回転の正解は別 |
| C23 反実仮想のポイント結果 | 模式例「最後の球が20 cm内ならどちらが得点した？」→観測からは確定不能 | Fの結果は実際のポイント。**要追加データ**として介入後の観測または仮定を固定した別課題 | 人手が必要（観測データでの真値は未同定） | 元の全景は観測プレーの確認用。介入後の映像が必要 | 高。相手の次の行動が変わり得る | 介入時点と追跡区間 | あり。介入が必要 | 観測された結果と仮定を記録、規則上の判定とプレー結果を区別 | 見送り。実動画QAの正解を根拠づけられない | N4は同じ観測との整合を問う |
| C24 カメラから見たポイント勝者 | 模式例「この画面の手前と奥のどちらのペアが得点？」→奥 | F `points.winner_team`、`point_winner_pair`、D `team_pair_assignments.court_side,scoring_team` とGのカメラ向き | 確定事実のみ | ポイント全体・4〜8 fps・全景を含む同期2視点 | 高。勝者・コート側・カメラ基準を結ぶ | 終端と勝者の位置が分かる範囲 | 限定的。終端と得点規則を使う | 勝者資料と独立照合、視点交換で手前奥の反転を検査 | 条件付き。視点依存の対応を検証し、反応だけで解けるか測る | E12の座標基準を変更。#4759ではE12保留 |

**表1の各行の根拠**

| 記号 | パス・行と対応する候補 |
|---|---|
| A 接触・時刻・観測範囲 | C01–03、C07、C11–12、C15、C19–20、C22。`event_streams.coverage` と `ball_events` の時刻・ラベル・対象内フラグ。 [coverage](../../../src/tennis_scene/analytics/db/models.py#L542) · [接触列](../../../src/tennis_scene/analytics/db/models.py#L626) · [映像fps](../../../src/tennis_scene/analytics/db/models.py#L345) |
| B 打点・着地・速度 | C02、C04–07、C16、C18。S4の幾何列と `bins_json` の版付き区分。浅深の境界はベースライン基準の0、2、4 m。 [幾何列](../../../src/tennis_scene/analytics/db/models.py#L857) · [台帳への投影](../../../src/tennis_scene/analytics/facts/observations.py#L435) · [深さ・レーンの実装](../../../src/tennis_scene/analytics/geometry.py#L728) |
| C ネット通過 | C03、C17、C20。通過行には主通過、時刻、幅内フラグ、球下端の余裕高、fit誤差がある。台帳の `net_crossing_time` は観測の主通過を確定する。 [DB列](../../../src/tennis_scene/analytics/db/models.py#L938) · [台帳投影](../../../src/tennis_scene/analytics/facts/spatial.py#L72) |
| D 選手・ペア | C08–10、C24。打者推定、選手IDの有効区間、ペア帰属、位置標本のスロット・トラック・座標。 [打者](../../../src/tennis_scene/analytics/db/models.py#L755) · [選手ID・ペア](../../../src/tennis_scene/analytics/db/models.py#L965) · [位置標本](../../../src/tennis_scene/analytics/db/models.py#L1069) |
| E サーブ系列 | C12–14。運用とGT双方の試行番号・再試行・結果・出典。台帳の `serve_replay_index` は重複観測の競合があるときに投影される。 [運用列](../../../src/tennis_scene/analytics/db/models.py#L1093) · [GT列](../../../src/tennis_scene/analytics/db/models.py#L1262) · [台帳の再試行処理](../../../src/tennis_scene/analytics/facts/serves.py#L245) |
| F ポイント・スコア | C20–21、C23–24。前後スコア、勝者、原因、決着打・終端、レビュー出典がある。 [points](../../../src/tennis_scene/analytics/db/models.py#L424) · [終了GT](../../../src/tennis_scene/analytics/db/models.py#L1209) |
| G 復元と #4759 | C08、C15–16、C19、C24。場面の3D球・選手位置・有効性、直接観測とカメラ投影を使用。実例5件は同じ `train.jsonl` の2、3、7、16、57行目。 [SceneResult](../../../src/tennis_scene/schema.py#L42) · #4759 N1–N5の仕様 · 実例JSONL（保存6） |

## 品質監査

**表2　合格基準の案（推論）と既存の監査結果（実測）**

| 何を検査するか | 自動か人手か | 合格基準の案 | 既存の監査結果（あれば値） | 出典（社内のパス or 先行研究名。先行研究名はリードが別途照合する） |
|---|---|---|---|---|
| 正答の来歴と再現性 | 自動 | 採用全件に事実ID・元の列・採用根拠・版。再生成でJSONLとmanifestのハッシュ一致。出典競合は保留 | #3754は全設問の根拠IDが台帳と読み出しに存在。#3808は固定出力と再生成の5ファイル×3構成が一致 | [#3754監査](../../runs/run-i3754-meiji-v6-ledger-qa/README.md) · [#3808再生成](../../runs/run-i3808-meiji-v6-remeasurement/README.md#照合の結果) |
| 型付き採点と境界 | 自動 | 正答の往復一致100%。許容差直内・外、時刻反転、列挙外、不正値を検査。新規のm・座標・順序は型と単位を固定 | v1の生成回答→採点は2,015/2,015。元MP4から2〜4視点の実デコードを確認した記録あり | [PR #3695](https://github.com/Motoki0705/tennis-lab/pull/3695) · [採点コード](../../../src/tasks/event_vlm/db_qa/scoring.py#L90) |
| 独立参照による事実の正しさ | 自動照合＋人手裁定 | 同一出典は独立分母から外す。問種・出典・回答別に照合数と不一致を公開。未解決の不一致は学習候補を保留 | #3754は183/183・66/66一致。#3808 reviewedは1/201・0/75不一致。Autoは2/158・1/41不一致 | [独立参照の定義](../../runs/run-i3718-meiji-v6-fact-hold-audit/README.md#照合の単位) · [再計測表](../../runs/run-i3808-meiji-v6-remeasurement/measured/report.md) |
| 提示映像から回答可能か | 抜き取り人手 | #4759の合意に沿い独立100例で、時刻・説明・3Dの整合95%以上。誤った真値、見えない、判定者不一致を別々に記録 | v4-r3 val SHAと一致する100問を確認。判定100件が空欄 | [#4759合意v1](https://github.com/Motoki0705/tennis-lab/issues/4759) · audit-100.jsonl（保存7） |
| ポイント・物理フレーム・試合の分割 | 自動＋媒体の由来照合 | 同一ポイント・元録画の物理フレームの重複0。独立valは試合単位。別エンコードの同一映像も由来で照合 | v2/v3に分割検査。v4-r3は重複0、`independent_evaluation=false` | [分割検査](../../../src/tasks/event_vlm/db_qa/generator.py#L67) · v4の入力契約 |
| 質問文・窓長・フレーム間隔の近道 | 自動＋抜き取り | trainで定数と映像なし基準を決め、同じvalで評価。#4759の表示情報監査は基準超過が10pt超で要点検、val30件未満は参考。質問文だけのモデル対照も測る | v4-r3のN1はval12問で定数83.33%、E05は21問で90.48%、いずれも表示情報による改善0pt。少数区分の正答の有無が重要 | v4-r3 `shape_audit`（保存5） · 監査仕様 |
| C01・C02の表示時刻から正解を推定できるか | 自動 | 同じ窓で正解時刻だけを変えても抽出列が不変であることを確認する。表示時刻の列だけから答える基準をtrainで固定し、valの±0.125秒以内率が問種ごとに正解を無作為に入れ替えた偶然の水準にとどまることを採用条件にする | 現行の生成器は対象フレームを通常の抽出列に追加する。C01・C02の固定格子での監査は未実施 | [対象フレームの指定](../../../src/tasks/event_vlm/db_qa/generator.py#L245) · [抽出列への追加](../../../src/tasks/event_vlm/db_qa/video_design.py#L363) |
| フレーム順と証拠区間への依存 | 自動対照＋人手 | 順序問題は反転対で両方正答を計測。時間問題は順入替・接触／終端区間マスクでの低下を測る。静的な配置問題は順入替での安定性を測る | フレーム順入替のモデル実測は未検証。N4では投影・提示時刻を揃えた窓対を実装 | v4のN4と監査仕様 |
| 多視点・候補順の整合 | 自動＋目視 | 同じ校正・時刻で再投影。N4は480×288でRMS≤4 pxを一致、≥9 pxを不一致。候補順を反転し、映像なし上限50% | v4-r3のN4はtrain 306対・val 82対、映像なし理論上限ともに50%。人手整合率は未検証 | v4-r3 `projection_audit`（保存5） · v4の採点仕様 |
| 量・希少回答・派生行の重み | 自動 | 元の設問ID・元打球・ポイント数、提示変種、回答別支持数を併記。性能区間はクリップまたはポイントで再標本化 | 混合SFT条件v2は均衡1,698行・1,116ユニーク問。v4-r3は重み付き1,911行・1,911 ID、N4は153 train打球から612行 | v2サンプリング報告（保存2） · v4の重み契約 |

**試算**　59.94 fpsの1.8秒窓（先頭をf0とする108フレーム）で、[一様抽出](../../../src/tasks/event_vlm/db_qa/video_design.py#L311)を16 fps・上限32フレームとし、正解を1フレームずつ変えて対象フレームを追加すると、[隣接2フレームの平均時刻](../../../src/tasks/event_vlm/sft/training/text.py#L75)を小数第1位まで表示した時刻列だけで、正解候補がf42〜44の3フレームに絞れる例があった。

## 件数と内訳

**表3　発表図用の件数・生成方式・映像入力**

件数は train / val。候補の `≤` は**上限の見積もり**で、明治1試合の既存行数や採用済みアンカーに、候補ごとに最大1問を割り当てた場合。視認性・不確かさ・重複・新規の採否検査を通過した件数は未測定。同じ事実を複数の候補が使うため、純増は元の設問と物理アンカーを照合して集計する。

| 集計対象 | 種数 | 件数・見込み | 教師の生成可否の内訳 | 必要な映像入力の内訳 | 根拠 |
|---|---:|---|---|---|---|
| #3668 設計時／PR v1 | 各12 | 実測 1,543/413 → 1,589/426 | v1は直接591、導出1,266、不確実158行 | v1の2/3/4視点＝685/654/676行 | [設計時集計](https://github.com/Motoki0705/tennis-lab/issues/3668#issuecomment-7450676235) · v1 manifest（保存8） |
| #3696 固定条件 v2 | 12 | 実測 1,574/419。均衡trainは1,698行・1,116ユニーク | 直接592、導出1,206、不確実195行 | 固定条件の2/3/4視点＝672/665/656行 | v2再現版manifest（保存9） · [混合SFT記録](../../nodes/event_vlm/000048-group-i3696-m2-mixed-sft-vs-baseline.md#要約と結論) |
| #3808 reviewed v3 | 12 | 実測 1,494/400。均衡trainは562問 | QA 1,894問すべて `confirmed` | 2/3/4視点＝625/612/657行 | v3 manifest（保存10） |
| #4759 v4-r3 全体（他の担当の作業中の版） | 旧7＋新5 | 実測1,911/488行。うちN4は612/164行、元打球153/41 | 新5種のうち表1の分類では確定事実のみ2、決定的に生成3 | 1/2/3/4視点＝776/541/564/518行。1視点はN4 | v4-r3報告（保存5） |
| C07・C08・C15・C16・C19 | 5 | **既存実測** C07 44/10、C08 96/24、C15 38/12、C16 97/26、C19 元打球153/41・表示行612/164 | 確定事実のみ2、決定的に生成3 | 同期複数4、単視点＋候補1 | v4-r3報告（保存5） |
| C01–06 | 6 | **推定上限** C01は `shot` に限った上限209/59。バウンド・ネット接触を含む接触全体の緩い上限は396/104。視認性監査を通った採用数は未測定。C02 ≤150/39、C03 ≤180/50、C04 ≤148/38、C05 ≤138/38、C06 ≤150/39 | 確定事実のみ6 | 単視点4、同期複数2 | C01は[保存3](#保存先)の `train.jsonl`・`val.jsonl` からE01の確定 `contact_kind` を事実IDごとに集計。[照合用ハッシュ](../../runs/run-i3808-meiji-v6-remeasurement/measured/after-SHA256SUMS.txt) · [reviewedのtrain確定行](../../runs/run-i3808-meiji-v6-remeasurement/measured/facts.csv) · [val確定行](../../runs/run-i3808-meiji-v6-remeasurement/measured/facts.csv) |
| C09–14 | 6 | **推定上限** C09 ≤215/60（打者アンカー）、C10 ≤192/54（4スロット）、C11・C12の緩い上限は連続ラリー34/7。C11で両打法が出るのは14/3（フォア先11/3、バック先3/0）。サーブから6秒以内に両方が出るのは14/2（フォア先11/2、バック先3/0）。C13・C14 各≤47/11（1ポイント最大1問、先行試行の可視数は未測定） | 確定事実のみ4、決定的に生成2 | 単視点4、同期複数2 | [台帳確定行](../../runs/run-i3808-meiji-v6-remeasurement/measured/facts.csv) · [保存3](#保存先)のE09とE01 · v3 QA manifest（保存10） |
| C17・C18・C20・C24 | 4 | **推定上限** C17 ≤180/50（主ネット通過）、C18 ≤210/60（初速アンカー）、C20 ≤43/11（既存原因QA）、C24 ≤40/8（勝者ペアの確定行） | 確定事実のみ3、人手が必要1 | 同期複数4 | [台帳確定行](../../runs/run-i3808-meiji-v6-remeasurement/measured/facts.csv) · [再計測QA](../../runs/run-i3808-meiji-v6-remeasurement/measured/report.md) |
| C21–23 | 3 | **今回の採用案0問**。追加の媒体・教師による供給量は未測定 | 人手が必要3 | 得点盤・回転計測・介入観測を各1種 | [スコアと試合結果のDB契約](../../../src/tennis_scene/analytics/db/models.py#L424) |
| **拡張候補合計** | **24** | **採用案11、条件付き10、見送り3** | **確定事実のみ15、決定的に生成5、人手が必要4、保留込み0、LLM合成が必要0** | **単視点8、同期複数12、単視点＋候補1、追加媒体・観測3** | 表1の集計 |

**C11の数え方。** reviewed v3 の `train.jsonl` と `val.jsonl` で、E09の根拠となる各打球のIDをE01と照合した。最後のサーブ以降、グラウンドストロークとボレーの `_forehand`・`_backhand` の初出フレームを比べ、1ラリーを1件と数えた。6秒の判定にはサーブから両方が揃うまでのフレーム差と元動画のfpsを使った。視認性と時刻の不確かさを監査した後の採用数は未測定。

## 保存先

調査時に各manifest/reportが列挙した24ファイルのハッシュがすべて一致した。以下はリポジトリのルートを起点とし、ファイル名の末尾に行番号を付したものがある。

- 保存1　保存先（git 管理外）: `.worktree-outputs/parent-2750-issue-3668/event_vlm/db_qa`
- 保存2　保存先（git 管理外）: `.worktree-outputs/lead-4759-qa-expand/replay/v2/sampling_report.json`
- 保存3　保存先（git 管理外）: `.worktree-outputs/parent-3714-issue-3808-primary/issue-3808/restore-main/remeasured/reviewed_sequence/qa`
- 保存4　保存先（git 管理外）: `.worktree-outputs/parent-3714-issue-3808-primary/issue-3808/restore-main/remeasured/reviewed_sequence/qa/val.jsonl:285`
- 保存5　保存先（git 管理外）: `.worktree-outputs/lead-4759-qa-expand/v4-r3/report.json`
- 保存6　保存先（git 管理外）: `.worktree-outputs/lead-4759-qa-expand/v4-r3/train.jsonl`
- 保存7　保存先（git 管理外）: `.worktree-outputs/lead-4759-qa-expand/audit-100.jsonl:1`
- 保存8　保存先（git 管理外）: `.worktree-outputs/parent-2750-issue-3668/event_vlm/db_qa/meiji-v6-db-qa-v1/manifest.json`
- 保存9　保存先（git 管理外）: `.worktree-outputs/lead-4759-qa-expand/replay/v2/manifest.json`
- 保存10　保存先（git 管理外）: `.worktree-outputs/parent-3714-issue-3808-primary/issue-3808/restore-main/remeasured/reviewed_sequence/qa/manifest.json`
