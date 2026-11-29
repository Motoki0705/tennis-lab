# Meiji-4cam ボール検出証拠と目視監査

対象は [#2741](https://github.com/Motoki0705/tennis-lab/issues/2741) の `meiji_4cam/video_000` 全69 clip、cam0–3。元の構造化datasetを読み取り、専用storeに `ball_detection/{camera}` と現行 `ball_points/{camera}` を保存する。各nodeは標準component、入力assembler、artifact codecを使う。検出器は `pipeline.yaml` の既定ConvNeXt T8、FP32、288×512、batch 4、stride 4、backfill、窓中心順、subpixelあり、score ≥ 0.5。native heatmap、最大8候補、5×5 patchと窓の出自を保存する。checkpointと設定ファイルのSHA-256は [再生スクリプト](replay_evidence.py) に固定した。既存実測の同じ検出器はCUDA allocatorのピークが allocated 1.367 GiB、reserved 2.010 GiBだったため、共有GPUの `half` 枠を使う。 [元動画での計測記録](../../nodes/tennis_scene/000043-run-scene-x3d-dpt-20261116.md)

共有queueのcheckoutと `TENNIS_RUN_ID` から起動する。出力の `replay-inputs.json` に入力媒体のSHA-256、元フレーム軸、解決済み検出設定を記録する。 `attempts/<job-id>/progress.json` は完了clipとcomponent参照を保持し、 `recording.json` は経過時間、ピークRSS、CUDA allocatorのピークと採取できた場合のNVMLメモリを記録する。台数・clip数・入力不一致で停止する。

## 初回再生と検出証拠の検証

初回GPU job `0-8204076044662224748_2026-11-29T03-45-55-337775251Z_2160341_i2741-meiji4-ball-evidence.job` は commit `016bb6e140531ef6a2c0e116b50445a74d5caee9` で全69クリップを実行した。キューの再現情報採取は13:05:25 JST、最終クリップの完了は14:03:29.059、jobの終端は14:03:51.967だった。node経過時間の合計は `ball_detection` 2,754.48秒、`ball_points` 544.39秒だった。

最後の計測JSON保存で設定内の `MappingProxyType` の直列化に失敗し、jobは終了値1だった。`progress.json` に552 nodeの実行済み参照が残った。計測用設定をJSON値に変換し、実入力preflightで固定済み設定と同一であることを確認した。

再計測job `0-8204071119700321657_2026-11-29T05-08-00-299678342Z_3203458_i2832-meiji4-ball-resources.job` はcommit `eacae821aa1e6c0ea85b1ea2884fb7cf46d88e6e` で別のstoreに全69クリップを出力した。計測JSONと発行記録は `complete`、入力設定と552件のartifact参照は初回と同一だった。候補診断とsubsetは検証済みの初回storeを参照する。 [固定入力と設定](replay-inputs.json)

| GPU再計測 | 実測 |
| --- | ---: |
| 全工程の計測区間 | 2,840.66秒 |
| inferenceに配分されたホスト経過時間 | 220.23秒 |
| プロセスの最大RSS | 3.079 GiB |
| CUDA allocatorの最大allocated / reserved | 1.367 / 1.982 GiB |
| NVMLのdevice全体の最大使用量（0.5秒間隔） | 2.401 GiB |

inference区間は追加CUDA同期なしのホスト時間で計測した。生の計測JSONは再計測storeの `attempts/<job-id>/recording.json` に保持し、SHA-256とバイト単位の実測、stage別時間を保存した。 [GPU再計測の要約](gpu-resource-summary.json)

[完全性検査](diagnose_evidence.py) は69クリップ、4視点、184,912 camera-frame（train 118,412、val 36,380、test 30,120）を確認した。初回の発行記録とactive pointerを結び付け、552 descriptorと7,176配列のSHA-256、各cameraの全フレーム軸、checkpointと設定、`ball_points` の同一視点検出への依存を照合した。検査は121.84秒で終了値0、ピークRSS 1,113,232 KiBだった。

| 初回storeの証拠 | SHA-256 |
| --- | --- |
| `replay-inputs.json` | `7b25f1b3a9a3d1d3e3899026c74be8bcf1d446e7bef3b59231fac32a627d5d6d` |
| `attempts/<job-id>/progress.json` | `94773240d5f546c9131544ed03502bb96e6334cf0f9acae590b67c5c24173926` |
| `verified-evidence/evidence-manifest.json` | `3e52a9d059ff633dc1db49b96e5a5f58494b7618f83d9e51eb15fac916c9b25d` |
| [NMS先頭の監査](nms-first.json) | `38690bb05f0ac9946a6788f00d9f958c0dc22e5278ad734b8bfb370089d48691` |
| [val候補診断](val-candidate-diagnostics.json) | `50e6a848ee71e15dd7a3153f471b53aeda35d371b37fce9da4887de1d2c9c11e` |

### NMS先頭とargmax

全184,912件でscoreは一致した。native cellは184,911件で一致し、元画素の座標差は同一cellで最大0.000245 pxだった。座標もビット単位で一致したのは136,593件。唯一のcell不一致はtrainのclip_035 cam2 frame 1771で、窓の開始frame 1768、時間index 3、同score 0.9051754のargmax `(67, 27)` とNMS先頭 `(67, 28)` だった。候補診断では両者の出自を区別し、K=1とK=8の先頭に復号した同じraw argmaxを使う。

### valの外部2D参照に対する候補診断

位置一致は元画素距離が厳密に4 px未満。gross errorはFHD対角長比で換算した10・20・40 pxを厳密に超える距離。`observed` は画像内かつ外部参照のvisibleフラグあり。`approved_all` は既存importと同じ画像内位置。`raw誤検出` は位置参照があり、raw scoreが0.5以上で、距離が4 px以上の例を指す。 [評価規約 #2831](https://github.com/Motoki0705/tennis-lab/pull/2828)

| 外部参照の層 | 件数 | 閾値前 recall@1 / @8 件数 | 閾値後 recall@1 / @8 件数 | 正解候補なし 閾値前 → 後 | raw誤検出でtop-8に正解あり 閾値前 → 後 |
| --- | ---: | ---: | ---: | ---: | ---: |
| observed | 22,747 | 4,213 / 5,278 | 3,521 / 3,538 | 17,469 → 19,209 | 273 → 17 / 10,132 |
| candidate_supported | 1,598 | 99 / 194 | 77 / 77 | 1,404 → 1,521 | 27 → 0 / 529 |
| estimated | 10,224 | 95 / 364 | 35 / 35 | 9,860 → 10,189 | 101 → 0 / 3,042 |
| interpolated | 1,006 | 66 / 121 | 36 / 38 | 885 → 968 | 11 → 2 / 276 |
| approved_all | 35,575 | 4,473 / 5,957 | 3,669 / 3,688 | 29,618 → 31,887 | 412 → 19 / 13,979 |

`observed` のrecall@1/@8は閾値前18.52% / 23.20%、閾値後15.48% / 15.55%。位置が一致する候補は閾値前で76.80%、閾値後で84.45%の例に残らなかった。raw誤検出10,132件のうちtop-8に一致候補が残ったのは閾値前273件（2.69%）、閾値後17件（0.17%）。FHD相当20 px超のraw誤検出2,136件でも、閾値後に一致候補があったのは17件だった。

`observed` に一致したraw 3,521件のうち、現行の採否処理は43件（1.22%）を棄却した。内訳はlinear gateで6件、その後のconsensusとturn restorationを含む処理で37件。採用点12,678件のLOESS変位は中央値3.17 px、p95 9.85 px。採用されたraw正解3,478件中798件が4 px境界を越え、採用されたraw誤検出9,200件中2,515件が4 px未満に入った。同じ採用maskで比較した20 px超はLOESS前1,341件、LOESS後1,375件だった。

### 一致幅による候補recallの変化

一致は外部参照からの距離が幅未満の候補とした。各幅を元画像とFHDの対角長の比で換算した。全映像の元解像度は1920×1080で、FHD相当4 pxの50集計（5 status区分×10指標）は元画素4 pxの保存値と一致した。raw誤検出の分母は幅ごとに、score ≥ 0.5で距離が幅以上のargmaxとした。閾値前と後で同じ分母を使った。 [status別の一致幅と母数](val-reference-offsets.json)

| 一致幅（FHD相当） | recall@1 / @8 閾値前 | recall@1 / @8 閾値後 | top-8に一致候補なし 前 → 後 | raw誤検出内でtop-8に一致候補あり 前 → 後 |
| --- | ---: | ---: | ---: | ---: |
| 4 px | 18.52% / 23.20% | 15.48% / 15.55% | 76.80% → 84.45% | 2.69% → 0.17%（273 → 17 / 10,132） |
| 10 px | 54.14% / 68.24% | 42.94% / 43.32% | 31.76% → 56.68% | 22.96% → 2.24%（892 → 87 / 3,885） |
| 20 px | 66.29% / 85.59% | 50.63% / 51.13% | 14.41% → 48.87% | 57.21% → 5.34%（1,222 → 114 / 2,136） |

表のrecallと一致候補なしの分母はvalの外部参照 `observed` 22,747件。4 px幅ではscore閾値を固定したまま候補を1個から最大8個に広げても、一致が増えたのは17件（0.07ポイント）だった。同じ閾値で候補を再選択する余地は、この幅での位置一致に限ると小さい。下流の指標への効果は後段の比較で確かめる。

### 外部2D参照とlinear gate後の位置差

valの各clip・cameraで、参照が `observed` かつ画像内でvisible、linear gate後の検出が `observed` である状態が t−1、t、t+1 にそろう11,290点を調べた。clip端の各2 frameを中心から除き、固定した参照の時刻 t に対して検出の時刻を変更した。半frameは隣接する2検出点の平均。±2 frameの列は、ずらした先にも検出がある例を集計した。 [位置差の分布と計算結果](val-reference-offsets.json)

| 検出の時刻オフセット（frame） | 件数 | 距離の中央値（px） |
| ---: | ---: | ---: |
| −2 | 10,669 | 15.84 |
| −1 | 11,290 | 9.84 |
| −0.5 | 11,290 | 6.70 |
| 0 | 11,290 | 6.03 |
| +0.5 | 11,290 | 7.23 |
| +1 | 11,290 | 10.51 |
| +2 | 10,686 | 16.66 |

同時刻の距離は4 px未満が28.7%、10 px未満が76.9%、20 px超が11.1%。中央値は4 pxの一致幅を上回った。距離40 px未満・検出速度3 px/frame超の8,556点で、残差（参照−検出）を検出速度方向に射影した時刻差の中央値は−0.046 frame（p25 −0.375、p75 +0.264）。速度方向に直交する絶対距離の中央値は3.21 pxだった。試した一律の時刻移動では、同時刻より位置の一致が悪化した。

検出速度は `(d[t+1] − d[t−1]) / 2` のノルムを使った。速度0–3、3–8、8–15、15–100 px/frameの区間（上端を含まない）で、同時刻の距離の中央値は順に7.15、6.05、5.45、5.95 px。100 px/frame以上の110件では79.54 pxだった。この速度には検出位置の飛びも含まれうる。

| camera | 距離20 px未満の件数 | dx中央値（px） | dy中央値（px） | dx / dy 四分位範囲の幅（px） |
| --- | ---: | ---: | ---: | ---: |
| cam0 | 2,409 | −1.70 | −1.17 | 5.44 / 7.39 |
| cam1 | 2,838 | +0.24 | −0.98 | 4.70 / 5.78 |
| cam2 | 2,944 | −0.64 | −1.04 | 4.59 / 6.33 |
| cam3 | 1,846 | +1.17 | −4.46 | 5.01 / 6.48 |

dxとdyは元画素の参照座標から検出座標を引いた値。cam3は残差が画像の上方向に偏った。この位置差は参照と検出の両方の誤差を含み、4 pxのrecallが一致幅に敏感な理由を読むための目安になる。両者の誤差を個別に求めるには独立した中心座標が要る。

## 監査subsetの抽出

固定する入力はmultiview-v3〜v5の共通47/11/11分割、外部2D参照（clip_012/015/026は承認済みrev1を使用）、multiview-v4と同じイベントラベル、同一検出器のgate前heatmapと候補である。 `select_audit_subset.py` は検出artifactのevidenceだけを読み、保存heatmapを元のargmax・subpixel decoder・W−1/H−1変換で元画素に戻す。外部2D参照は別AIツール由来で、目視判定でも映像上の確認を記録する。

valとtestを独立に処理し、1件を `(clip_id, camera, 0始まりの元frame)` とする。seedは42。各poolでは `SHA-256([seed, split, pool, clip_id, camera, frame])` の辞書順で無作為順を固定する。スクリプトのJSONシリアライズを使う。以下の順に重複なしで各75件、計300件を抽出する。

1. 全camera-frameからの無作為抽出。
2. イベント近傍。 `events` に含まれるshot/bounce/netの中心±3 frameをclip端で切り、全4 cameraを対象に各25件。ある種別が足りない場合は残りのイベント近傍全体から補う。フレーム幅はラベルのuncertaintyで広げない。
3. rawと外部2D参照の不一致。参照が画像内で、raw score ≥0.5かつユークリッド距離がFHD相当20 px超、または参照が `observed` かつraw score <0.5。FHD相当値は元画像対角長/FHD対角長で換算する。
4. 外部2D参照が `estimated` または `candidate_supported`。画面外を示したケースも含める。

各層の不足を全体の未選択例から補い、実件数と重なっていた適格条件をprivate keyに残す。母集団の無作為標本は第1層の75件で、全300件の結果は層別に扱う。抽出は比較方式の採否・座標・設定と独立に固定する。

抽出規則は2026-11-29 12:45:43 JSTの commit `b082e637b029eb5e2d26b47db38cb94e8f36ea26` で固定した。初回storeからval/test各300件を重複なく抽出した。両splitで無作為、イベント近傍、raw不一致、外部参照不確実が各75件。イベント内訳はshot、bounce、net各25件。抽出は30.90秒、終了値0だった。

| `visual-subset/` の証拠 | SHA-256 |
| --- | --- |
| `private-key.json` | `67392f831a4d960527b8f68b6f1e9b8d677f534851e1e6c13370af3a6de4963c` |
| `render-input.json` | `c5c950d69ea85e292df3fcd7722e9388a829dd34e8c4c018804c319c776f976e` |
| `sheets/sheets.json` | `b06d06c27fe0d4db880c07d41ab63e3b5549f74ab3c2339160c492475cef0bf9` |

## 目視シートの仕様

- ケースを匿名IDで並べ、AI目視には映像・匿名の印・回答仕様だけを渡す。抽出層、split、適格条件、印の出自は `private-key.json` に保持する。参照statusとscoreは元の入力データで確認できる。
- 画像内の外部2D参照と、閾値前raw argmax＋最大7個のnative局所peakを同じ見た目の輪郭と文字で表示する。同じnative cellのpeakは重ねず、同一座標の印は共有する。文字順はケースごとにseed 42のハッシュで混ぜる。 `render-input.json` には映像位置と匿名の印だけを含める。
- t=0の全体縮小画像に拡大範囲を示す。印の和集合に48元画素の余白を加えて画像内で切り出す。最大320×240元画素の範囲に収まる印は同じタイルにまとめ、離れた印は追加タイルで覆う。2倍の最近傍拡大で中心の細部を示し、同じ切り出しの無印t=0も添える。−2、−1、+1、+2 frameは同じ範囲と全体縮小を無印で添える。clip端で取得できない文脈は欠けたframeとして明示する。
- 回答はケースごとに「球の印（文字）」「別の位置（元画像の x, y）」「見えない」「画面外」「判断不能」のいずれかを記録する。拡大画像の原点・倍率を残し、別座標を元画像へ戻せるようにする。見えない・画面外・判断不能を個別に保持し、元動画に基づく根拠を短く添える。回答を固定した後に印のprivate keyと照合する。

生成は790.33秒、ピークRSS 189,216 KiB、終了値0。全体シート600枚と拡大タイル2,796枚について、ファイルSHA-256、原点と倍率、取得できなかった時間オフセットを `sheets/sheets.json` に記録した。

### AI目視の結果

Codexが匿名ID順に、全体縮小と印の周囲を切り出した前後各2フレームを確認した。球の区別が難しい場合は、元の拡大タイルを開いてネットや人物との位置関係を確認した。判定の全600行と映像上の根拠を commit `4300d94af69edbb0a18073adbebd673e01f8c755` で固定してから、印と元画像の座標を照合した。 [匿名判定の記録](audit-decisions.jsonl)

| split | 固定件数 | 印で位置を確定 | 座標を記入 | 遮蔽 | 画面外 | 判断不能 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val | 300 | 156 | 21 | 4 | 0 | 119 |
| test | 300 | 146 | 20 | 3 | 0 | 131 |

無作為層75件で位置を確認できたのはval 45件、test 40件。外部参照の不確実層ではval 24件、test 19件だった。判定はCodexによる1巡で、2D採点の位置があるのはval 177件、test 166件。評価で使う確定負例は0件。 [監査ラベルと層別件数](audit-reference/audit-reference-manifest.json)

印は外部参照や検出候補の座標そのものを示す。印を選んだ行では、その印の位置がラベルになるため、同じ印を出力する方式が位置一致で有利になる。時系列で平滑化した座標は球の近くでも印から数px離れうる。印を選んだ302件を判定固定後にprivate keyと照合した。外部参照の印を選んだ259件では、印とraw argmaxの距離の中央値は12.48 pxだった。 [印の出自の集計](val-reference-offsets.json)

| split | 選んだ印 | 外部2D参照 | raw argmax | その他の局所peak |
| --- | ---: | ---: | ---: | ---: |
| val | 156 | 130 | 17 | 9 |
| test | 146 | 129 | 5 | 12 |
| 合計 | 302 | 259 | 22 | 21 |

参照変換はシート3,396枚のSHA-256を照合し、22クリップの `ball_2d_visual_audit.v1` を出力した。変換は17.56秒、ピークRSS 46,848 KiB、終了値0。 [評価形式](../../../src/tennis_scene/evaluation/ball3d/README.md)

| 判定と参照のファイル | SHA-256 |
| --- | --- |
| [匿名判定600行](audit-decisions.jsonl) | `d89a7d05eaca7753756d149f979e4bf06472f39459e3ccbaa87f6f49f2a283b8` |
| [監査ラベルmanifest](audit-reference/audit-reference-manifest.json) | `f5b09fd18637d36271af4724737faffbe7affae998556e2da2702a0e652955f8` |

## 実装時の検証

同梱のpytest 9件で抽出の再現性、clip端のイベント窓、候補・argmaxの境界、NMS同点、閾値とFHD換算、拡大シート、判定の変換を検証した。#2831の既存参照テスト2件も実行した。評価側のローダーで公開ラベル22ファイルを開き、媒体SHA-256とフレーム軸、600件の一意性と座標を確認した。

一致幅診断で解像度換算・厳密な境界・raw誤検出の共通分母を、時刻ずらしでclip端・欠測・半frameを確認するテストを2件追加した。既存分と合わせて13件を実行した。

本体のモジュール移動に合わせ、同梱スクリプトのimportを更新した。GPUの実行と同じ実装を再生する場合は上記jobのcommitを使う。記録初版のpreflightでは、固定したcheckpoint、設定、clip_000の4視点×2 nodeの組み立てを照合した。

## 入力と来歴の照合

### 分割と元映像

multiview-v3〜v5の割当と #2600 の保存済み割当がseed 42の47/11/11で一致した。全276本の元画素MP4のSHA-256をベンチマークの値と照合し、ffprobeで元解像度・FPS・フレーム数を確認した。各クリップの4台を同じ分割に割り当てた。元収録におけるクリップの時間区間と各カメラの元フレーム範囲は互いに重ならず、最短のクリップ間隔は7.338秒だった。開始前の得点状態が分割をまたいで一致する2組は、デュースとアドバンテージを繰り返した区間だった。69クリップの得点連鎖を実際の勝者と既存の軟式得点規則で再計算して照合した。 [分割の確定 #2605](https://github.com/Motoki0705/tennis-lab/issues/2605) · [#2600 の使用split](../group-i2600-motion-fusion/dataset.json)

既存のtestには #2542 のイベント採点用6クリップが含まれ、#2600 は固定test全11クリップと、その6クリップの独立ラベルで採点済み。 #2637 は4cam全69クリップの外部2D参照とRGBを用いて球像を計測済み。今回のtestは同一収録内の既使用splitとして扱い、selectorの設定選択はvalに限定する。 [#2542の採点区分](../../nodes/tennis_scene/000096-run-i2542-meiji-ball-events.md) · [#2600の結果](https://github.com/Motoki0705/tennis-lab/issues/2600) · [#2637の球像計測](../../nodes/ball_detection/000097-run-i2637-ball-image-difficulty.md)

### 外部2D参照とイベント

初版69 JSONはChatGPTから取得した別AIツールの出力として来歴を確認し、保存したZIPの全メンバーSHA-256と照合した。初版の生成モデル名と実行IDは未確認。初版での `observed` は軌道と整合する画像内の移動blob、`interpolated` は短い間隙の補間、`candidate_supported` は画像候補に近い推定、`estimated` は疎な観測や軌道に基づく推定である。評価には外部2D参照として使い、実際に球像を確認できるかは別のAI目視subsetで記録する。 [初版とrev1の来歴](../run-i2637-ball-image-difficulty/provenance.json)

clip_012（val）、015・026（train）は映像確認と4視点の3D整合で修正されたrev1を採用し、承認済み3ファイルのSHA-256と一致した。位置変更は順に2,101、3,312、5,043 camera-frame。採用版全体184,912 camera-frameのstatusは observed 124,268、interpolated 6,200、candidate_supported 6,320、estimated 48,124。各JSONのclip・camera・寸法、FPS、全frame数と0始まりのフレーム連番を照合した。clip_065の4台では既存importerが許容するファイル名末尾の `(1)` も確認した。外部JSONには動画SHA-256とPTSがないため、別manifestで照合に使った媒体と参照を固定した。イベントはmultiview-v4のv2 JSONとschemaに照合し、元のv1注釈SHA-256をv3 manifestに結び付けた。 [rev1受入](https://github.com/Motoki0705/tennis-lab/issues/1739#issuecomment-7131999600) · [イベントv2の記録](../../nodes/tennis_scene/000108-run-i2733-meiji-event-labels-v4.md)

### 検出器の学習

i935の学習時SHA-256に一致する `ball-mix-v1` の保存メタデータを使用した。TrackNet／Meiji／chat_annotationを等比率で混合し、Meiji valのrecall@8でepoch 9を選んだ。Meijiの収録は3camの `video_002` が学習24 clip、`video_000` がcheckpoint選定12 clip、`video_001` が旧holdout 21 clip。初期重みft-e13の学習と選定はTrackNetのgame1–8とgame9、当時のtestはgame10。 [i935の選択根拠](../run-i935-mixed-ft-val-recall-s42-r16-20260929/selection.json) · [ft-e13の実行記録](../../nodes/ball_detection/000009-run-i618-convnext-v2-ft.md)

4cam全276映像と学習store全429行の媒体SHA-256の一致は0件。3camの9元動画と4camの4元動画をffprobeし、元ファイル・収録時期・尺の違いを確認した。4camの最も早いコンテナ作成時刻もi935混合FTの終了から39日以上後だった。保存来歴上、学習・checkpoint選定にこの4cam収録のどの区間も含まれない。素材の再エンコードを探索する画像照合は対象外で、判定の根拠は保存メタデータ、実ファイルのhash、収録来歴である。

### 成果物の場所と再現

初回のstore、全artifactのhash、匿名シートは次の `OUT` にある。再計測の記録は `RESOURCE_OUT/attempts/<job-id>/recording.json` にある。GPU再生のコマンドと環境は共有キューの `.training_queue/repro/<job-id>/` の `run.json` と `repro.sh` に保持する。

```bash
OUT='/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2741-issue-2741-data/tennis_scene/precompute/meiji-ball-evidence/i2741-v1'
RESOURCE_OUT='/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2741-issue-2832-primary/tennis_scene/precompute/meiji-ball-evidence/i2832-resource-replay'
REPLAY_JOB=0-8204076044662224748_2026-11-29T03-45-55-337775251Z_2160341_i2741-meiji4-ball-evidence
```

`TRAINING_METADATA` は `ball-mix-v2/provenance/ball-mix-v1-metadata.json` の保存場所、`DATA_ROOT` は元のDATA rootの絶対パス。CPUの再現では成果物を照合用の新しい出力先に書き、下の `OUT` の出力ファイルを読み替える。

```bash
run=knowledge/runs/run-i2741-meiji-ball-evidence
PYTHONPATH=. .venv/bin/python -B "$run/audit_inputs.py" \
  --data-root "$DATA_ROOT" --output "$OUT/input-manifest.json"
PYTHONPATH=. .venv/bin/python -B "$run/audit_lineage.py" \
  --input-manifest "$OUT/input-manifest.json" --archived-training-metadata "$TRAINING_METADATA" \
  --output "$OUT/training-annotation-lineage.json"
PYTHONPATH=. .venv/bin/python -B "$run/diagnose_evidence.py" \
  --input-manifest "$OUT/input-manifest.json" --evidence-root "$OUT" \
  --progress "$OUT/attempts/$REPLAY_JOB/progress.json" --output "$OUT/verified-evidence"
PYTHONPATH=. .venv/bin/python -B "$run/select_audit_subset.py" \
  --input-manifest "$OUT/input-manifest.json" --evidence-root "$OUT" --output "$OUT/visual-subset"
PYTHONPATH=. .venv/bin/python -B "$run/render_audit_sheets.py" \
  --input-manifest "$OUT/input-manifest.json" --render-input "$OUT/visual-subset/render-input.json" \
  --output "$OUT/visual-subset/sheets"
PYTHONPATH=. .venv/bin/python -B "$run/publish_audit_reference.py" \
  --input-manifest "$OUT/input-manifest.json" --selection "$OUT/visual-subset" \
  --sheets "$OUT/visual-subset/sheets" --decisions "$run/audit-decisions.jsonl" \
  --output "$OUT/visual-subset/audit-reference"
```

`REPLAY_JOB` は `.job` を除いたID。目視回答をJSONLに固定してから、[参照変換](publish_audit_reference.py) に `--input-manifest`、`--selection`、`--sheets`、`--decisions`、`--output` を渡す。各行は `case_id`、`answer`、`reason` を持ち、座標回答（`coordinate`）には `center_px` を加える。印の文字、`occluded`、`out_of_frame`、`unknown` を受け付ける。変換後は #2831 の `ball_2d_visual_audit.v1` で保存する。

位置差と一致幅の診断では上記の初回storeを `OUT` に指定する。検証済みmanifestに固定されたval 11 clip×4視点の検出artifactと外部2D参照を読み、判定を固定した後のprivate keyを照合する。 [診断スクリプト](diagnose_reference_offsets.py)

```bash
run=knowledge/runs/run-i2741-meiji-ball-evidence
check_dir=$(mktemp -d)
PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -B "$run/diagnose_reference_offsets.py" \
  --evidence-root "$OUT" --output "$check_dir/val-reference-offsets.json"
cmp "$check_dir/val-reference-offsets.json" "$run/val-reference-offsets.json"
```

位置差と一致幅の診断は82.55秒、ピークRSS 1,013,868 KiB、終了値0だった。保存したJSONのSHA-256は `8eaf6edeb87366a03acce13b190b4b1dada2b163ec8979ee273b2e21711f9af9`。 [診断結果](val-reference-offsets.json)

初回の入力監査は62.34秒・ピークRSS 1,041,136 KiB、来歴照合は38.86秒・1,042,456 KiBで終了値0。保存したCPU成果物のSHA-256を次に示す。

- `fcbe86a3718b3622b5d25d44837f5ec0f470b2509f4e414ea28223cd90fd95c8` [入力manifest](input-manifest.json)
- `39d1769a4e067d94945ff5bee48f16c27c92d1920d93242e281a430b600b990a` [学習・外部注釈の来歴](training-annotation-lineage.json)
