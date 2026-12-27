# 明治3カメラの共有校正と球の3D

固定した3台の収録（`meiji_3cam`、57クリップ）から、収録ごとに1組のカメラと時刻のずれを求め、
欠測つきの球の3Dを作る。元データは読むだけで、注釈・動画は SHA-256 を照合する。
結果の数字と限界は [E028](../../../../knowledge/research/4891-qwen4-fm/experiments/E028.md) にまとめた。

```bash
run() { .venv/bin/python -m src.tasks.mono_scene_fm.multiview.build "$1" --root "$DATA" --work "$WORK" "${@:2}"; }
run stills               # 各動画の中央値画像（動画ごとに再開できる）
run paint                # コートの白線の位置
run check                # 当てはめに使わないクリップ・収録・線での誤差（組ごとに再開できる）
run publish --output "$OUT"   # 全クリップで当てはめ直し、版を作る（上書きしない）
```

`DATA` は `data/` と `archive/` を持つ保管場所の根、`WORK` は作業場所。CPU だけで動く。

| ファイル | 役割 |
|---|---|
| `source.py` | クリップ、元動画での開始フレーム、`observed` の球だけを読む |
| `lens.py` | cam0 は魚眼、cam1・cam2 は放射歪みの2項レンズ |
| `paint.py`・`observe.py` | 中央値画像の白線を測る。初期値だけに手動のコート点を使う |
| `solve.py` | 球の再投影と白線の距離を同時に小さくするカメラと時刻（ずれ＋一定の進み） |
| `ball3d.py` | 既存の `triangulate_points` による3Dと無効の理由 |
| `validate.py`・`checks.py`・`report.py` | 交差検証、保存校正との比較、バウンド・重力・ネットの確認 |
| `events.py` | 球の3Dだけから、サーブ・打点・バウンド・ネットの候補とコマの範囲を出す |
| `rally.py` | シングルスのルールで、フォールトと最後の接触を決める。次のサーブの位置と矛盾しないかも確かめる |
| `toss.py` | サーブ前の放物線から、トスが手から離れるコマを見積もる |
| `propose.py` | 上の3つをまとめ、人が確かめる一覧を作る |
| `sheets.py`・`review.py` | 1つの問いごとに、球を追って切り抜いたコマを番号つきで並べた画像を作る |
| `page.py`・`page.html` | AI の答えと画像から、本人が確かめる画面のフォルダを作る（公開はしない） |
| `confirm.py` | 本人の答えを案に入れ、確認済みの版にする |

単眼 FM の例を作るファイルは[別の表](#単眼-fm-の例を作る)にある。

## 座標と時刻

世界はネット中央の地面が原点、X が横、Y が縦、Z が上（m）。cam0・cam1 は Y 負側、cam2 は正側にある。
尺度と向きはコートの白線だけが決めるので、線が足りないときは例外で止まる。
画素は 1920×1080 の元画像。**歪みがあるため、`K,R,t` だけの投影では合わない**（cam0 で特に大きい）。
FM の例では、下の歪みなしの映像とその `K,R,t` を使う。

cam0 の元動画フレーム `n` のとき、カメラ `c` は `n + offset + rate × (n − origin)` を写す。
2D は隣り合う `observed` の2コマの間だけを線形に読み、欠けたコマをまたがない。

## 公開する版

`calibration.json`（収録・カメラ別）、`validation.json`、`paint.npz`、`overlays/`、クリップ別の NPZ と `manifest.json`。
NPZ の先頭の軸は時刻の基準にしたカメラ `B`（そのカメラのフレーム番号 `F` が行）、`V` は視点。

| キー | dtype・shape | 意味 |
|---|---|---|
| `ball_3d`, `valid` | float32 [B,F,3], bool [B,F] | 位置（m）と有効。無効な行は 0 |
| `reason` | uint8 [B,F] | 無効の理由。番号は manifest の `reasons` |
| `observed`, `used` | bool [B,V,F] | その時刻に2Dがある視点、位置の計算に使った視点 |
| `reprojection_px` | float32 [B,V,F] | 元画像での再投影誤差。位置か2Dがなければ NaN |
| `view_frame` | float64 [B,V,F] | 各視点のクリップ内フレーム（小数） |
| `raw_frame` | int64 [V,F] | 元動画のフレーム番号 |

## プレー中の区間の案

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.multiview.propose --balls "$BALLS" --output "$OUT"
```

`BALLS` は上の球の版。**出力は案で、注釈ではない**（`manifest.json` の `status` は `proposal`）。コマはすべて cam0 のクリップ内。
区間はトスのリリースから最後の `in_point` の接触までで、`contact_runs` が同じ区間を返すことを確かめてから書き出す。

| ファイル | 内容 |
|---|---|
| `points.json` | サーブ1本ごとのリリース・最後の接触・終わり方・フォールト・1本目か2本目か |
| `events.json` | クリップ別の接触。`seen_between` は球が見えた前後のコマ、`doubts` は疑う理由（意味は `rally.py`） |
| `review.json` | 人が確かめる項目。見るカメラ、コマの範囲（cam0 と各カメラ）、案、`clear`（案の根拠がそろっているか） |

下手のサーブは見つけられない。サーブが見つからないクリップは `manifest.json` の `excluded` に出る。

## 画像での見直しと確認の画面

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.multiview.review --root "$DATA" --balls "$BALLS" --proposal "$OUT" --output "$SHEETS"
.venv/bin/python -m src.tasks.mono_scene_fm.multiview.page --proposal "$OUT" --answers "$ANSWERS" --sheets "$SHEETS" --output "$PAGE"
```

`review` は項目ごとに再開できる。放物線が見えないトスは `--centres` で中央のコマを、手が隠れるトスは `--also` で別のカメラを渡す。
標準の画像で決められない項目は、`--plan` のファイルにカメラ・コマ・幅を書いて足す。

`ANSWERS` は AI の答え。案の版は変えず、別のフォルダに置く。

| ファイル | 内容 |
|---|---|
| `release.jsonl`・`end.jsonl` | 1行1答えで追記する。同じ `key` は最後の行が有効。`calculated`（計算の案）、`ai`、`verdict`（`frame`・`before_clip`・`cannot_tell`）、`conf`（2 はっきり見える、1 迷う、0 決められない）、`reason` |
| `decided.json` | 本人に聞かない終わりと、その理由 |
| `choices.json` | 終わりの項目に足す選択肢（例: 入っていた場合のコマ） |

画面はトス全件と、疑いが残る終わりだけを、確かめる必要の高い順に並べる（順番の規則は `page.rank`）。
答えは `reviews_e028_meiji3_v1` に入り、計算の案・AI の案・本人の答えが別々の欄に残る。

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.multiview.confirm --proposal "$OUT" --items "$PAGE/items.json" --answers "$REVIEWS" --balls "$BALLS" --output "$EVENTS"
```

`REVIEWS` は答えを1行1件で書き出したファイル。`EVENTS` は確認済みの版（`status` は `confirmed`）で、案の版は変えない。
すべての問いに答えが1つずつあり、始まり < サーブ < 終わりで、クリップの中に収まり、区間が重ならないときだけ書き出す。
クリップの開始前のリリースは、答え方によらず 0 コマ目とする。本人に聞いていない終わりは計算のままで、`manifest.json` の `ends_not_asked` に出る。
`events.json` の接触は計算のままで、終わりが動いた区間の `in_point` だけを直す。

## 単眼 FM の例を作る

1例は1クリップ全長×1台で、match_001 と同じ形にする。採点の設計・基準・数字は E028 の手順5にある。
版はすべて、読むものの SHA-256 を manifest に持ち、上書きしない。3D の教師以外は、そのカメラの映像と校正だけから作る。

| ファイル | 役割 | 実行場所 |
|---|---|---|
| `rectify.py` | 歪みなしの 1920×1080 映像と仮想カメラ。以後はこの映像だけを読む | CPU |
| `inputs.py` | カメラ・時刻の表。学習と同じ読み方。**manifest の SHA-256 はコードに固定** | CPU |
| `ball2d.py` | 球の2D。`detect` は i935 と a1024 を同時に求め、`build` で方式ごとの版にする | GPU・CPU |
| `ball_check.py` | 球の2Dが、球の3D教師の投影に当たる割合を、収録・クリップ・カメラ別に数える | CPU |
| `people.py` | `observe` は人物検出・骨格・外見、`recover` は HMR2 と GVHMR。標準再構成の部品をそのまま使う | GPU |
| `compare.py` | `observe --match` の結果を match_001 の保存済みの結果と比べる | CPU |
| `players.py` | 3台の対応づけと2段の三角測量、体を推定するカメラの選択。`undecided` の時刻には関節がない | CPU |
| `handedness.py` | 2D骨格の左右の取り違えを、教師の側だけで直す。決められない時刻と、3D の肩と腰が水平に90度を超えて逆を向く時刻は `undecided` にする。`players` が使う | CPU |
| `pose_scores.py` | 2D関節を数える信頼度のしきい値を、骨格のモデルごとに登録する。**登録のないモデルの骨格では止まる** | — |
| `fill_boxes.py` | 1台だけでは骨格がない時刻に、ほかの台と前後の時刻の3Dから枠を描く。その台の観測は使わない | CPU |
| `fill_poses.py` | 描いた枠を、標準の骨格の部品に検出として渡して読む。保存済みの検出も一緒に読み直し、同じ値にならなければ書き出さない | GPU |
| `filling.py` | 1台だけでは骨格がない時刻に骨格を足す。先に、ほかの2台との対応づけで見つかった検出、次に、描いた枠の骨格（`--fills`）。足した後に3台の体幹が合わなければ外す。何をどこに足したかを残す。`players` が使う | CPU |
| `middles.py` | 左右の名前が要らない、腰と肩の中点の3D。ほかの2台から外れたカメラ（`astray`）も見つける。`players` が使う | CPU |
| `disagreement.py` | 3D関節が、どれかのカメラの2D関節から外れているかの判定。`placement` は関節を外すのに、[確認ページ](#3dの品質を見る確認ページ)は見直す時刻を示すのに使う | CPU |
| `placement.py` | 体を cam0 の時刻へ移して配置する。2D から外れた関節は当てはめにも教師にも使わない。体のない時刻にも、腰の中点から骨盤の位置だけを置く（`position_valid`）。骨盤が腰の中点から**水平に** 35 cm を超えて離れた時刻は、体の有無によらず `off_hips` に印を付ける（位置と体は消さない）。manifest に段ごとの再投影誤差・足首・骨の長さを残す | CPU |
| `skeletons.py` | 1台だけの骨格と枠。一度も見つからない側を `undetected_sides` に残す。追跡をつなぐ判定だけ match_001 と違う（`rules`） | CPU |
| `agreement.py` | 1台だけの骨格の抜けと取り違えを、`players` の対応づけと比べて数える。match_001 と同じ規則の値も並べる | CPU |
| `teacher.py` | 球・体・区間を各カメラの時刻で読んだ教師。位置だけの時刻は、骨盤の重み（`player_pelvis_weight`）だけが 1。`off_hips` の時刻は、どの重みも 0 | CPU |
| `data.py` | 学習と採点の読み込み。**どの収録を学習・検証に使うかは、ここの `RECORDINGS` だけで決める**（入力表の `split` は全行 `val` のまま） | — |
| `score.py` | `evaluate configured --meiji-val`。学習に使う収録と検証の収録に分けた点（`by_use`）、収録別の点、手前と奥の選手に分けた点と足元の副の指標（`sides`）。3カメラを学習したモデルでは、両方を混ぜた平均を `summary.json` に出さない | GPU |
| `pairs.py` | 2つの手法の差を、クリップを対にして95%区間つきで出す。1手法に学習 seed の数だけ評価の出力を渡す | CPU |

```bash
M="src.tasks.mono_scene_fm.multiview"; V=(--videos "$VIDEOS" --videos-sha256 "$VIDEOS_SHA")
python -m $M.rectify --root "$DATA" --balls "$BALLS" --output "$VIDEOS"
python -m $M.inputs "${V[@]}" --output "$INPUTS"
# GPU: scripts/meiji/submit.sh submit e028 vjepa|ball|people|bodies|fills（-trial は3クリップ）
python -m $M.compare "$RUN/match/match_001-clip_063" --data "$DATA/data" --skeletons "$MATCH_SKELETONS" --aflink "$AFLINK" --output "$REPORT"
python -m $M.skeletons --inputs "$INPUTS" --stores "$OBSERVATIONS" --aflink "$AFLINK" --output "$SKELETONS"
python -m $M.fill_boxes "${V[@]}" --inputs "$INPUTS" --skeletons "$SKELETONS" --stores "$OBSERVATIONS" --balls "$BALLS" --output "$FILL_BOXES"
# GPU: FILL_BOXES をサーバーの fill-boxes に置き、submit e028 fills。結果の drawn/ が DRAWN
python -m $M.players "${V[@]}" --inputs "$INPUTS" --skeletons "$SKELETONS" --stores "$OBSERVATIONS" --balls "$BALLS" --fills "$DRAWN" --output "$PLAYERS"
python -m $M.placement "${V[@]}" --players "$PLAYERS" --recovered-from "$RECOVERED_FROM" --bodies "$GVHMR" --balls "$BALLS" --output "$BODIES"
python -m $M.agreement --inputs "$INPUTS" --stores "$OBSERVATIONS" --aflink "$AFLINK" --skeletons "$SKELETONS" --players "$PLAYERS" --output "$REPORT"
python -m $M.teacher --inputs "$INPUTS" --bodies "$BODIES" --balls "$BALLS" --events "$EVENTS" --output "$TEACHER"
python -m $M.ball2d build --inputs "$INPUTS" --detections "$DETECTIONS" --method i935 --output "$BALLS_2D/balls-i935"  # a1024 も同じ
python -m $M.pairs --left "$EVAL"/e029-vjepa-comb{,-43} --right "$EVAL"/e013-vjepa-fm "$EVAL"/e015-vjepa-fm-43 --output "$REPORT"  # 左−右
python -m $M.ball_check --inputs "$INPUTS" --found "$BALLS_2D" --balls "$BALLS" --points "$EVENTS/points.json" --output "$REPORT"
```

サーバーの gpu キューは1ホスト1スロットなので、ジョブは必ず `--cpus 1` で投入する（2以上は始まらない）。並列数は `meiji3_people.sh` と `people.THREADS` に明示する。

`RECOVERED_FROM` は、GVHMR に渡した `players` の版。`placement` は、体を推定したカメラ・映像の切れ方・2D関節が `PLAYERS` と同じことを確かめ、違えば止まる。
同じなら、左右や位置の規則だけを替えた版に、GVHMR をやり直さずに同じ体を使える。

`players` の NPZ では、`rows` は検出の行番号のままで、描いた枠の骨格を使った所は −1。その行番号は `drawn`（`--fills` のファイルの中の番号）にある。
由来は `fill_source`（0 検出、1 対応づけで見つけた検出、2 描いた枠）、足した骨格を読んだ cam0 の時刻は `filled`。`--without-fills` なら何も足さない。

体のない時刻の位置は、**骨盤の損失だけ**に使う（`player_pelvis_weight`、`player_position_smoothed`）。採点には入らない。規則と、その合否は E028 にある。

`people observe` は、終わったクリップを同じ出力先で再利用する（コードと設定が同じときだけ）。選手の番号は 0 が Y 負側、1 が正側。

## 標準パイプラインの試合に同じ規則を当てる

`match_pipeline` が残した2D（球・検出・骨格）から、球・選手・体を上と同じ規則で作り直す。試合の出力は読むだけで、書き換えない。3台以上のカメラと、両側が1人か2人の試合に使える。1人対2人でもよい。人数は試合の出力に記録された `players_per_side`（1つの数か、`[y < 0 の側, y > 0 の側]`）を使い、その人数がそろわなければ止まる。

| ファイル | 役割 | 実行場所 |
|---|---|---|
| `match_cameras.py` | パイプラインの校正の代わりに使うカメラと、クリップごとの画面のずれを1つのファイルにする | CPU |
| `match_solve.py` | 球と白線から試合の校正を解く。`--fit` のクリップで解き、残りで確かめる | CPU |
| `match_clips.py` | 試合を読む。時計が採用されていない、検出の行が欠けている、別の検出の骨格である、のどれかなら止まる | CPU |
| `recorded_clips.py` | 試合の出力がないクリップを、動画・カメラ・時計・注釈した球の記録にする。`people observe --clips` の結果を記録の `observations/` に置くと、`match_ball` から後の段が `--match` でそのまま読む | CPU |
| `match_ball.py` | 注釈者が見た球を三角測量し、`ball3d` と同じ形で書く | CPU |
| `match_players.py` | `boxes` は枠を描き、`players` は規則を当て、`placed` は体を置く。出力は Meiji-3 の同じ段と同じ形 | CPU |
| `match_poses.py` | `drawn` は描いた枠を、`all` は保存済みの全検出を読む。`bodies` は体を推定する | GPU |

```bash
IN="--match $MATCH --cameras $CAMERAS"   # 分割が未定の試合は --undecided-split match_007 も足す
python -m $M.match_cameras --calibration "$MATCH_DATA" --motion "$MOTION" --output "$CAMERAS"      # 同じ収録の校正と、測った動きがある試合
python -m $M.match_solve --match "$MATCH" --fit match_003-clip_000 ... --output "$CAMERAS"          # 校正がない試合。始まりは scene のカメラ
python -m $M.match_cameras --solved "$CALIBRATION" --output "$CAMERAS"                             # 校正・動き・時計が1つのファイルにある試合
python -m $M.match_ball $IN --output "$BALLS"
python -m $M.match_players boxes $IN --output "$BOXES"
python -m $M.match_poses check $IN --model rtmpose-x --boxes "$BOXES"                        # 骨格のモデルが同じか。GPUなし、数秒
# match_001 の骨格は TensorRT の ViTPose-H なので、--model vitpose-h --engines "$ENGINES"
python -m $M.match_poses drawn $IN --model rtmpose-x --boxes "$BOXES" --output "$DRAWN"      # GPU
python -m $M.match_players players $IN --boxes "$BOXES" --fills "$DRAWN" --output "$PLAYERS"
python -m $M.match_poses bodies $IN --runtime pytorch --players "$PLAYERS" --output "$BODIES"                  # GPU
python -m $M.match_players placed $IN --players "$PLAYERS" --bodies "$BODIES" --balls "$BALLS" --output "$PLACED"
```

試合の出力がないクリップは、先に記録を作る。`--match` に記録、`--media` に動画のある試合を渡せば、上の段がそのまま動く。

```bash
python -m $M.recorded_clips --match "$MATCH_DATA" --clip clip_024 ... --calibration "$BALLS_3D" --recording video_002 --balls "$ANNOTATIONS" --players-per-side 1 --output "$RECORD"
# GPU: submit.sh submit match people match_006 undecided-split。結果の observations/ を RECORD に置く
```

サーバーでは `scripts/meiji/submit.sh submit match drawn match_007 rtmpose-x undecided-split`、`... match bodies match_007 pytorch undecided-split` で投入する。入力の置き場所は `match_people.sh` の先頭にある。`drawn` を投入する前に、同じ引数で `match_people.sh check` を実行すると、GPU を待たずに骨格のモデルの違いが分かる。どちらも最後に一度だけ書き出すので、途中で止まったら初めからやり直す。体のモデルの動かし方は `--runtime` で選ぶ。重みは同じで、`pytorch` は明治3カメラの教師と同じ FP32、`match-build` は試合を作った時と同じ TensorRT の FP16。`... match bodies-trial MATCH RUNTIME clip_NNN` は1クリップだけを計算し、2つの動かし方を比べる時に使う。試合の出力に動画がなければ、同じ動画を持つ試合を `--media` で渡す（sha256 を照合する）。

**クリップの長さ**: 約30 Hz に間引いて4,096コマ（137秒）まで。体を続けて読む GVHMR の、位置の表の長さで決まる。メモリーの節約ではなく、収録を丸ごと渡した間違いを止める役もある。`match-build` のエンジンは2,048コマ（68秒）までなので、それより長い体があれば、`bodies` はモデルを動かす前にクリップ名を出して止まる。`pytorch` で動かす。

**カメラ**: `--cameras` を省くと、採用された scene のカメラをそのまま使う。渡すと、カメラを置き換え、そのカメラに対する画面のずれを2Dから引く。ずれは一定の分とクリップごとの動きの両方を含み、画面のどこでも同じ px か、カメラの回転（場所ごとに px が違う）で書く。引くのは読み込みの1か所だけで、映像を読むモデルに渡す枠と骨格では足し戻す。映像にレンズの歪みが残る試合では、カメラごとに `lens`（OpenCV の k1・k2）を書く。歪みも同じ1か所で、ずれより先に取り、足し戻す時は最後に戻す。どの段も使ったファイルの sha256 を記録し、違うカメラで作った段はつながらない。コートの寸法は、どの試合も線の外側の縁までで測る（`paint.py`）。パイプラインの `shared_court` は線の中央に当てるため、混ぜると大きさが合わない。

**時計**: scene が使った時計を、カメラのファイルの `clock` で置き換えられる。測った補正は `match_cameras --clock` で足す。録画が同じ絵を2回書いた所は `repeats` に入れる。そこから後、そのカメラのコマは1つ遅れる。どちらもない試合の結果は変わらない。

**選手の並び**: `rows` などの選手は、y < 0 の側が先、y > 0 の側が後。同じ側の2人は最初の対応づけの順で、その後の対応づけは、同じ検出を多く共有する方に合わせる。人数は `manifest.json` の `per_side` にある。確認ページでは、同じ側に2人いる時だけ名前に A・B が付く（1人対2人なら `near`・`far-a`・`far-b`）。左右を決めるには、肩と腰が3台以上に写っている必要がある。

**2人が重なる所**: 画面で2人が重なると、1つのカメラの検出を2回の組が別の選手に渡すことがある。その検出は誰のものにもせず、残りのカメラで三角測量する。数は `manifest.json` の `disputed` に残る。1人のコマの 5% を超えると、選手が入れ替わったとみなして止まる。この 5% は、match_001 での最大 0.9%（すべて重なりだった）を見て置いた値で、入れ替わりの例から決めたものではない。

**最初の選択**: 試合には「1台だけでの選択」がないので、3台の対応づけの結果を使う。Meiji-3 の9本で置き換えると、できた3D関節は手前が全部、奥が99.3%同じだった。

**外れた追跡**（`rejoin.py`）: 滞在が短くて選ばれなかった追跡を、同じ選手の続きとして足す。条件は、ネットの同じ側にいる、選手と時刻が重ならない、1台以上のカメラの検出が同じ人の枠で隙間をつなぐ、つながる相手が1人に決まる、の全部。足した追跡も、足さなかった追跡と理由も、`manifest.json` の `left_out` に残る。隙間は埋めない。カメラがつなぐかを調べるのは、検出だけの最初の対応づけの1回だけで、枠を描き足した後の対応づけはその結果に従う。そこで追跡をつなぐ根拠は、最初の対応づけがその選手に割り当てた検出だけで、同じ時刻に2台そろっていることが要る。描いた枠には別人が写ることがあり、1台だけでは人の位置が決まらない。後の対応づけで追跡が切れ、切れ目の近くの標本が誰のものでもない検出だけからできている時は、その標本を捨ててつなぐ。最初の対応づけに2台以上でいた選手が、最後の対応づけのどのカメラにもいない時刻は、数を `vanished`、コマを `vanished_frames` に残す。体の大きさは使わない。Meiji-3 の55本では、同じ人の骨の長さでも110組中15組が10%を超えてずれ、別人でも375組中108組が10%以内だった。Meiji-3 の版では、この規則を使っていない。

**骨格のモデル**: 1つの試合の全部の枠で同じにする。点数の意味も、腰や肩とみなす場所もモデルごとに違うため、混ぜると止まる。`pose_scores.py` にしきい値がないモデルでも止まる。`all` で読み直した骨格は、どの段にも `--poses` で渡す。

**分割**: `splits.json` で全クリップが test の試合は、名前を `--undecided-split` で渡した時だけ「分割は未定」として読み、出力にそう残す。match_001 の test は、名前を渡しても読まない。

## 3Dの品質を見る確認ページ

この収録の版と、[標準の再構成](../../../tennis_scene/README.md)で作った試合（カメラ3〜4台、選手2〜4人）を、同じ作りのページで見る。CPU だけで動く。

| ファイル | 役割 |
|---|---|
| `inspection.py` | 1クリップの共通の形 `Clip` と、動画に描くもの・3Dの JSON・品質の数字・注意・並び順 |
| `inspect_meiji3.py` | この収録の版を `Clip` にする |
| `inspect_match.py` | 標準の再構成の試合を `Clip` にする。match_001 は固定した split を照合し、**test と除外のクリップは開かずに止める** |
| `inspect_placed.py` | 後処理をした試合（`match_players placed`・`match_ball` の版）を `Clip` にする。3Dは、カメラの動きとレンズの歪みを戻して映像に重ねる。「映像の骨格から外れる」の線は、重みありの三角測量なので身長の 15% |
| `inspection_files.py` | 動画・JSON・一覧を書く。一覧に載ったクリップは飛ばすので、止まっても続きから進む |
| `static/inspection.html` | ページ。`sets.json` にある組をすべて並べる |

```bash
python -m src.tasks.mono_scene_fm.scripts.inspect_match --match "$MATCHES/match_001" --teacher "$FM_TEACHER" --site "$SITE" --plain --jobs 2
python -m src.tasks.mono_scene_fm.scripts.inspect_placed $IN --players "$PLAYERS" --bodies "$PLACED" --balls "$BALLS" --output "$SITE/match_007" --plain --jobs 2
python -m src.tasks.mono_scene_fm.scripts.inspect_views "${V[@]}" --inputs "$INPUTS" --players "$PLAYERS" --observations "$OBSERVATIONS" \
  --ball2d "$DETECTIONS" --ball3d "$BALLS" --events "$EVENTS" --bodies "$BODIES" --output "$SITE" --plain
# 前の版と並べる: --before "$OLD_SITE" --before-players "$OLD_PLAYERS" --motion "$MOTION" を足す
```

`inspect_match` は最後に `sets.json` と `index.html` も書く。`SITE` の直下は3カメラの組で、クリップ名は収録名（`video_000` など）のまま、ページだけが試合名で表示する。
判定の保存先は組ごとに分かれる（3カメラは `reviews_3cam_3d_v1`、試合は `reviews_match_NNN_3d_v1`）。

- `--before` は、同じクリップの前の組。`d/<clip>.json` の `before` に前の3D・体・外した区間・左右を直した区間・外れた区間、`index.json` の `before` に前の数字が入り、
  悪くなった所は注意に出る。`cover` は3Dの関節がある割合、`pose` は体まで置けた割合。動画の選手の窓は前の組と同じ枠を追うので（`--before-players`）、描き込みのない動画は前の組から写す。
- 体がなく位置だけの時刻は `place`（骨盤）、足した骨格を読んだ時刻は `filled`、カメラが 2 px を超えて動いた時刻は `moved`（カメラ、始め、終わり、最大 px）。
  0.5秒より短い切れ目はつなぐ。元の測定は `--motion` の JSON で、`clips` の下のクリップ・カメラごとに `frame`（そのカメラのコマ）と `px`（収録の中央値からのずれ）を持つ。
- `--teacher` は、本人が確認したトスを持つ FM の教師。渡さないと、プレーの始まりはサーブの接触になる（ページにもそう出る）。
- 標準の再構成には、左右を直す・正解から外す段も、球の検出器もない。その数字は `null` で、ページには「なし」と出る。
- 標準の再構成の球は注釈から作り、見えない時刻も推定で埋まるので、**3Dがある割合はほぼ100%になる**。代わりに、球が見えたカメラが2台未満の割合（`guessed`）を見る。
- 選手は cam0 から見て手前・奥に分け、同じ側に2人いるときは左を A、右を B とする（クリップ全体の X の中央値）。
- カメラの時刻合わせ（`camera_clock`）がある試合は、各カメラのコマをその時刻で選ぶ。
