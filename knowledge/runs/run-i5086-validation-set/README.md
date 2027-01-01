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

## 結果を見る前に決めた条件

Issue本文に、採点の前（2027-01-01）に書いた。

- **ボールの正解**　既存の注釈で「見える」（`observed`）とされた点と、欠けたコマを目視で補った点（[ball_supplement.json](ball_supplement.json)）。見直したのは、3Dの球の投影か、前後8コマ以内の注釈から位置を予想できるコマ。見えない・判断できないコマは採点しない。画面の外へ出たと3Dから分かるコマの予測は誤検出。
- **ボールの採点**　前回と同じ関数。映像を1280×720へ縮小して公式の前処理・後処理に通し、1080pで6画素以内を検出とする（15画素でも確かめる）。
- **選手の正解**　#4891 が復元した身体の全頂点を各映像へ投影した外接枠（[player_truth.py](player_truth.py)）。match_002・003 の cam1 は広角レンズの歪みが映像に残るので、その歪みも含めて投影する。枠の半分以上が画面の外にある選手と、姿勢を測れない区間が0.5秒（30コマ）を超える選手は採点しない。
- **選手検出の採点**　IoU 0.5以上で一対一（0.3でも確かめる）、信頼度0.30以上。重なる場面は、枠の10%以上がほかの選手の枠と重なるコマ。
- **追跡と選手抽出**　DINOの検出（0.30以上）、ViTPose-Hの姿勢、CLIP-ReIDの特徴を共通にした4条件ずつ。追跡の入力・設定は #964、抽出の4条件は #2634 と同じ。コートの領域は main の既定値（ダブルスの幅）。選別後の枠は、正解の枠とIoU 0.5以上なら選手、正解や採点しない選手に一部だけ重なるものは判定しない、どれにも重ならなければ非選手。位置の分からない選手がいるコマでは、非選手を数えず、適合率にも使わない。
- **集計**　全画像の件数を合わせた値を主とし、設置別の表を付ける。95%区間は、設置の中でクリップを選び直すブートストラップ（2,000回、seed 5086）。
- **推論**　TensorRT・FP16。座標を扱う部分はFP32。前回のFP32の結果と同じ映像で照合し、検出率の差が0.1ポイント以内のモデルだけ使う。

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
.venv/bin/python $run/cameras.py --matches $MATCHES --reconstruction $E028 --output $run/results/cameras.json
.venv/bin/python $run/result_tables.py --results $run/results > $run/results/tables.md
.venv/bin/python $run/result_figures.py --results $run/results
.venv/bin/python -m pytest $run/test_validation_set.py
```
