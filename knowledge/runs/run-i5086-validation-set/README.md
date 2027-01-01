# 付録A.1の検証セット `meiji-2d-val-v1` と、4表の測り直し（#5086）

`data/tennis_multiview/matches` から代表的な32クリップ（112映像、119,302画像、1080p・59.94 fps）を選び、ボール検出・選手検出・選手Tracking・コート校正による選手抽出の4表を同じ映像で測り直した。表と考察の正本は [Issue #5086](https://github.com/Motoki0705/tennis-lab/issues/5086)、全ての表は [results/tables.md](results/tables.md)。前回（シングルス4クリップ）の記録は [run-i5086-2d-limits](../run-i5086-2d-limits/README.md)。

## 検証セット

一覧は [validation_set.json](validation_set.json)、選び方のコードは [choose.py](choose.py)（実行すると同じ32本を選び直す）。

| 設置 | 内容 | 試合 | クリップ | 画像 |
|---|---|---|---:|---:|
| S1 | ダブルス、濃い影、4台 | match_001 | 8 | 19,552 |
| S2 | ダブルス、逆光と木の影、4台 | match_002・003 | 4＋4 | 41,508 |
| S3 | シングルス、晴れ、3台 | match_004–007 | 2×4 | 28,188 |
| S4 | 1人対2人（1本は1対1）、夕方、3台 | match_008 | 8 | 30,054 |

- 候補は、3Dの身体がある match_001–008 のクリップ。#4891 がテスト用に閉じている match_001 の11本は、開けずに除いた。
- 設置ごとに8本の組を2万通り作り、球径、手前と奥、球の速さ、選手の高さ（手前、奥）、選手の重なりの分布が、候補全体に平均して最も近い組を採った。検出器の結果は使っていない。
- **限界**　撮影場所は全て同じ大学のコートで、カメラの高さ・距離・画角も似ている（[results/cameras.json](results/cameras.json)）。別の会場やカメラ配置での性能は、この結果からは分からない。
- **以前の実験との重なり**　`match_004/clip_007` と `match_005/clip_001` は、前回の4クリップのうちの2本（`video_000/clip_007`、`video_001/clip_001`）と同じラリー。この4本は #964 の追跡方式と #2634 の選別の比較にも使われた。cam0 は、前回は広角（116–119°）の映像、今回は画角88°の映像。match_001 は、選別の既定値（ダブルスの幅、滞在率25%）を決めた #2440 でも使われた。追跡と選別の規則にとって、完全に未知の映像ではない。

## 結果を見る前に決めた条件

採点の前（2027-01-01）に、Issue本文かこのREADMEに書いた。コートの領域の幅、重なりの定義、ブートストラップの回数とseedは、Issueにはなく、このREADMEだけに書いた。

- **ボールの正解**　既存の注釈で「見える」（`observed`）とされた点と、欠けたコマを目視で補った点（[ball_supplement.json](ball_supplement.json)）。見直したのは、3Dの球の投影か、前後8コマ以内の注釈から位置を予想できるコマ。見えない・判断できないコマは採点しない。画面の外へ出たと3Dから分かるコマの予測は誤検出。
- **ボールの採点**　前回と同じ関数。映像を1280×720へ縮小して公式の前処理・後処理に通し、1080pで6画素以内を検出とする（15画素でも確かめる）。
- **選手の正解**　#4891 が復元した身体の全頂点を各映像へ投影した外接枠（[player_truth.py](player_truth.py)）。match_002・003 の cam1 は広角レンズの歪みが映像に残るので、その歪みも含めて投影する。枠の半分以上が画面の外にある選手と、姿勢を測れない区間が0.5秒（30コマ）を超える選手は採点しない。
- **選手検出の採点**　IoU 0.5以上で一対一（0.3でも確かめる）、信頼度0.30以上。重なる場面は、枠の10%以上がほかの選手の枠と重なるコマ（前回は選手以外の人との重なりも含めたので、前回の列とは比べられない）。
- **追跡と選手抽出**　DINOの検出（0.30以上）、ViTPose-Hの姿勢、CLIP-ReIDの特徴を共通にした4条件ずつ。追跡の入力・設定は #964、抽出の4条件の選び方は #2634 と同じ。ただしコートの領域は、#2634 のシングルスの幅（中央から4.115 m）ではなく、main の既定値のダブルスの幅（5.485 m）。選別後の枠は、正解の枠とIoU 0.5以上なら選手、正解や採点しない選手に一部だけ重なるものは判定しない、どれにも重ならなければ非選手。位置の分からない選手がいるコマでは、非選手を数えず、適合率にも使わない。
- **集計**　全画像の件数を合わせた値を主とし、設置別の表を付ける。95%区間は、設置の中でクリップを選び直すブートストラップ（2,000回、seed 5086）。
- **推論**　TensorRT・FP16。座標を扱う部分はFP32。前回のFP32の結果と同じ映像で照合し、検出率の差が0.1ポイント以内のモデルだけ使う。

## 正解の確かさ

**ボール**　見えている球は94,568点で、うち2,296点（2.4%）を目視で補った。注釈の作成・補完・確認はどれもAIエージェントが行い、人による再確認はしていない。

- 既存の注釈から320点を無作為に選び、映像を切り出して確かめた（AIの目視）。球の上にあったのは307点。12点は小さすぎて判断できず、1点は約11画素ずれていた。
- 補完の見直しには、答えの分かるコマを混ぜた。球のあるコマ388のうち343（88%）で見つけ、球のないコマ388のうち383（99%）で「ない」と答えた。見つけた位置の誤差は中央値0.2、95%点1.5画素。
- 補いきれていない球は、約550点（全体の0.6%）と見積もる。内訳は、見直したコマでの見落とし（12%）が約310点と、抜き取らなかったコマの分が約240点。「隠れている」と判断済みの2,493コマは約1割の244コマだけを見直し、25コマで球が見えた。ほかに、位置を予想できない3,406コマは見ていない。2,296点を補っても検出率の変化は1ポイント以内だったので、残りの影響は0.1–0.3ポイントほどと考える。
- 元の注釈だけで採点しても、検出率の差は1ポイント以内（[tables.md](results/tables.md) の「条件を変えた場合」）。

**選手**　採点した枠は376,789。

- 4モデルがそろって見逃した枠は2,491（0.7%、[results/missed_players.json](results/missed_players.json)）。40枠を無作為に選んで見ると、29枠は前の選手に体の大半が隠れた場面、2枠は暗い影の中の選手、9枠は正解の枠のほうが体より狭いか、ずれていた。正解の誤差による見逃しは全体の0.15%ほどと見積もる。手前側の検出率の差（99.3–99.6%）はこれと同じ程度なので、順位は付けられない。
- 身体の復元には、DINOとViTPose、またはRF-DETRとRTMPoseの2D結果を使っている。検出器から完全に独立した正解ではない。1台で見逃しても、ほかの台か前後のコマから枠ができるので、どちらの見逃しも数えられる。

## 推論の照合（TensorRT・FP16）

前回の映像（`video_000/clip_000`、3台、3,030画像）で、FP32の結果と比べた（[results/engines.txt](results/engines.txt)）。どのモデルも、検出率の差は0.1ポイント以内だった。TOTNetの比較相手は、前回使ったFP16 autocast。

| モデル | 検出率 FP32 → TensorRT | 1画像の時間 |
|---|---:|---:|
| TrackNet V2 | 29.99 → 29.99 | 6.4 ms |
| WASB | 38.51 → 38.48 | 4.4 ms |
| TOTNet | 56.44 → 56.47 | 33.5 ms |
| YOLOv8x（640） | 84.03 → 84.01 | 9.9 ms |
| YOLOv8x（1280） | 96.29 → 96.32 | 20.9 ms |
| RF-DETR-L | 94.09 → 94.04 | 14.0 ms |
| DINO（Swin-L） | 97.57 → 97.61 | 150.7 ms |

時間は、ほかのGPU処理と同時に動かしたときの値を含むので、速さの比較には使わない。姿勢とCLIP-ReIDの特徴は、#964 が保存したFP32の特徴と3映像で比べた（[check_features.py](check_features.py)）。関節の位置の差は95%点で0.03画素以内、特徴のコサイン類似度は下位0.1%でも0.9999を上回る。この特徴で4つの追跡方式を動かすと、8,464の検出のうち、軌跡の分かれ方が変わったのは BoT-SORT＋Pose で7、Deep OC-SORT＋Pose で3、StrongSORT++の2条件で0だった。

## 結果の要点

全ての値は [results/tables.md](results/tables.md)、条件どうしの差の区間は [results/differences.md](results/differences.md)。

- **ボール**　奥側の検出率は TrackNet V2 14.3%、WASB 26.2%、TOTNet 34.2%。奥の見逃しの57–78%は、0.25秒を超えて続く区間にある。外れた予測は、WASBでは隣のコートや地面に止まった別の球が多く（48例中33例、目視で分類。例ごとの判定は残していない）、TOTNetでは画面の同じ場所に出続けるものが多い（[results/wrong_outputs.json](results/wrong_outputs.json)）。WASBの見逃しのうち、別の場所への予測は27%で、残りは何も出力していない。
- **選手検出**　奥側は90.3–97.7%。選手どうしが重なる場面では、どのモデルも75–87%に下がる。
- **選手Tracking**　IDF1は StrongSORT++ の2条件が約93%で、ほかの2方式より約9ポイント高い。連結後は差が1.5–3.0ポイントに縮まる。姿勢を加えた効果は見られない（−0.03ポイント、区間 −0.66–+0.50）。#964 の4クリップでの2.5ポイントの向上は、1本（`video_001/clip_001`、88.50→96.32%）だけから出ていた。今回は同じラリー（`match_005/clip_001`）で94.18→84.63%と逆になった。1回のID切替でクリップの値が数ポイント動くため、数本の結果では判断できない。映像・校正・コートの領域・正解がどれも替わっており、逆になった原因は切り分けていない。
- **選手抽出**　画像上の選別からコート内の滞在時間に替えると、非選手の誤採用が160,245件から20件に減り、再現率も2.7ポイント上がる。軌跡の連結を加えると、再現率は1.17ポイント下がる（#2634 の4クリップでは1.0ポイント上がっていた）。
- **下げているのは「跳びで切る」処理**　連結の規則は、断片をつなぐ前に、足元の跳び（前後0.25秒ずつの中央値が3 m以上離れる）で軌跡を切る。切る処理だけを止めると、再現率は95.83%に上がる（+1.80ポイント、区間 +1.02–+2.71。非選手の誤採用は165枠）。つなぐ処理だけを止めると91.92%に下がるので、つなぐこと自体は役に立っている。
- **切った箇所の89%は同じ選手**　選手の軌跡を切った187か所のうち167か所は、前後とも同じ選手だった。その前後15コマで、検出した枠の下端は中央値で21画素動いたが、投影した身体の下端は4画素しか動いていない。167か所のうち77か所は、ほかの選手と重なる場面だった。カメラが低いので、奥のベースラインの中央では、足元の縦1画素のずれが0.30–0.38 mに当たる（[results/cameras.json](results/cameras.json)）。切れた断片が滞在率25%に届かないと、選手が落ちる（[selection_losses.py](selection_losses.py)）。
- **規則の前提**　この切断は「余分に切っても、ほかのカメラとの対応付けがつなぎ直す」という前提で作られている（`src/tasks/player_association/geometry/switches.py`）。ここでは1視点の中で測っているので、その回復は含まない。

`selection_losses.json` の合計（16,476）は、`failures.json` の「選別で外れた」（16,435）と少し違う。前者は選別前の全ての軌跡、後者は採用した軌跡と選手を対応付けるので、1人に枠が2つあり、片方だけが採用されたコマで差が出る。

`wrong_outputs.py` と `missed_players.py` は、目視に使った画像も書き出す。画像には人が写るので、ここには置かない。

## 再現

`MATCHES` は `data/tennis_multiview/matches`、`IMPORT` は試合のフォルダにない球の注釈、`E028` は #4891 の3D、`ROOT` は `ckpt/` と `third_party/` のあるrepo root、`OLD_OUT` と `OUT` は前回と今回の出力先。GPUの処理は training queue から投入した。

```bash
run=knowledge/runs/run-i5086-validation-set; old=knowledge/runs/run-i5086-2d-limits; export PYTHONPATH=$PWD
.venv/bin/python $run/choose.py --matches $MATCHES --imported $IMPORT --reconstruction $E028            # 検証セットの確認
.venv/bin/python $run/player_truth.py --videos $run/validation_set.json --matches $MATCHES --reconstruction $E028 --checkpoints $ROOT/ckpt --output $OUT/player_truth
.venv/bin/python $run/ball_review.py sheets --matches $MATCHES --imported $IMPORT --reconstruction $E028 --output $OUT/ball_review
.venv/bin/python $run/ball_review.py collect --matches $MATCHES --imported $IMPORT --reconstruction $E028 --output $OUT/ball_review \
  --decisions $OUT/ball_review/decisions --supplement $run/ball_supplement.json
for action in export build; do .venv/bin/python $old/engines.py $action tracknetv2 wasb totnet yolov8x-640 yolov8x-1280 dino-swinl --root $ROOT --external $OLD_OUT/external --engines $OUT/engines; done
.venv/bin/python $old/predict_ball.py --source matches --data $MATCHES --videos $run/validation_set.json --external $OLD_OUT/external --output $OUT/predictions --engines $OUT/engines
bash $old/people.sh $MATCHES $ROOT $OLD_OUT ../i5086-validation-set/people 'yolov8x-640 yolov8x-1280 rfdetr-l dino-swinl' --videos $run/validation_set.json --batch 8 --engines $OUT/engines
.venv/bin/python $run/person_features.py --matches $MATCHES --detections $OUT/people/dino-swinl_every1_trt16 --root $ROOT --pose-engine $VITPOSE_ENGINE --output $OUT/features
.venv/bin/python $run/track_players.py --features $OUT/features --matches $MATCHES --reconstruction $E028 --aflink $AFLINK --output $OUT/tracks
.venv/bin/python $run/score_detection.py ball --matches $MATCHES --imported $IMPORT --reconstruction $E028 --ball $OUT/predictions/matches --output $run/results/ball.json
.venv/bin/python $run/score_detection.py people --players $OUT/player_truth --people $OUT/people --output $run/results/people.json
.venv/bin/python $run/score_tracking.py --players $OUT/player_truth --tracks $OUT/tracks --output $run/results/tracking.json
.venv/bin/python $run/failures.py --matches $MATCHES --reconstruction $E028 --players $OUT/player_truth --people $OUT/people --tracks $OUT/tracks --output $run/results/failures.json
.venv/bin/python $run/selection_losses.py --matches $MATCHES --reconstruction $E028 --players $OUT/player_truth --features $OUT/features --tracks $OUT/tracks --output $run/results/selection_losses.json
.venv/bin/python $run/missed_players.py --matches $MATCHES --players $OUT/player_truth --people $OUT/people --output $run/results/missed_players.json --sheet $OUT/missed_players.jpg
.venv/bin/python $run/wrong_outputs.py --matches $MATCHES --imported $IMPORT --reconstruction $E028 --ball $OUT/predictions/matches --output $OUT/wrong_outputs
.venv/bin/python $run/differences.py --results $run/results
.venv/bin/python $run/cameras.py --matches $MATCHES --reconstruction $E028 --output $run/results/cameras.json
.venv/bin/python $run/result_tables.py --results $run/results > $run/results/tables.md
.venv/bin/python $run/result_figures.py --results $run/results
.venv/bin/python -m pytest $run/test_validation_set.py
```
