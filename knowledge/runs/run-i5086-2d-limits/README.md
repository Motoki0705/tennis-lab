# 付録A.1「2D検出・Trackingの限界」の評価（#5086）

一般的な撮影環境のシングルス4クリップ×3視点（12映像、10,491コマ、1080p・59.94 fps）で、公開重みのボール検出3モデルと人物検出3モデルを採点した。表と考察の正本は [Issue #5086](https://github.com/Motoki0705/tennis-lab/issues/5086)、知見は [run ノード](../../nodes/ball_detection/000102-run-i5086-2d-limits.md)、全ての表は [results/tables.md](results/tables.md)。

## 結果を見る前に決めた条件

- **正解**　ボールは既存の注釈を使い、欠けだけを目視で補う（ユーザーの決定、2026-12-31）。GPU時間の上限なし（同日）。
  選手は、3視点から復元した身体を各映像へ投影した枠を使う（ユーザーの決定、同日。注釈の枠での採点を見た後に変更）。
- **ボール**　映像を1280×720へ縮小し、各モデルの公式の前処理・後処理を通す。予測中心が720pで4画素（1080pで6画素）以内なら検出。感度確認は720pで10画素。
  - 検出率 = 検出できた球 ÷ 目視できる球の全数。違う場所への予測も見逃しに数える（WASBの公式の集計は、これを見逃しに数えない）。
  - 適合率 = 検出できた球 ÷ 採点するコマの予測の全数。ほかの視点と前後の軌跡から、球が画面の外にあると求めた67コマの予測は誤検出。
  - 隠れている・判断できない・プレー外のコマは、どちらにも使わない。
  - 採点するのはこのラリーの球。隣のコートの球を検出した場合も「違う場所への予測」になる。
  - 窓は1コマずつずらす。公式の3コマおきの結果も併記する。TOTNetは必ず1点を出すため、球がないコマは常に誤検出になる。
- **選手**　IoU 0.5以上で一対一に対応付ける。相手には選手以外の人も含める。しきい値は全モデル0.30。コートの位置による選別と追跡より前の出力を採点する。投影した枠の半分以上が画面の外にあるコマは採点しない。
  - 重なる場面 = 選手の枠の10%以上が、ほかの人の枠と重なるコマ。
- **手前・奥**　カメラから見たネットの前後。球は注釈の三角測量、選手は注釈の枠の下端をコート面へ投影した位置で決める。

結果の一部を見た後に加えたもの:

- 止まった球を除いた感度確認（`resting`）。主表には使わない。
- 選手の正解を3Dの枠へ変更した。この採点の条件（IoU 0.5、枠を広げない、画面内が半分以上）は、3Dの枠での検出率を見る前に決めた。
- 注釈の枠での採点（感度確認）では、頭と胴が画面の外にある72件を除いた。
- 独立したレビューの指摘による修正（以下は注釈の枠での値）。選手の後ろに立つ名前のない人（70コマ）が重なりの判定から漏れていたため加えた。重なる場面は169コマから239コマになり、検出率は YOLOv8x（640）72.2→67.8、YOLOv8x（1280）89.9→81.6、DINO 89.3→80.3、RF-DETR-L 85.8→82.8 に変わった。全体の検出率の変化は0.1ポイント以内。

## 正解

| | 既存 | 補完 | 採点 |
|---|---:|---:|---:|
| 目視できる球 | 8,909 | 382 | 9,291 |
| 画面の外に出た球 | 0 | 67 | 67 |
| 選手の枠（3D、主条件） | — | — | 20,712（半分以上が画面外の206件と、完全に画面外の64件を除く） |
| 選手の枠（注釈、感度確認） | 20,558 | 306 | 20,792（手足だけの72件を除く） |

- 球の注釈が欠けた1,582コマを全て見直した。残る1,133コマは、隠れている・判断できない490と、サーブの準備などプレー外の643で、採点しない。プレー外の多くは `video_001/clip_001` のf376–536（3カメラ）。
- 補った球の位置は、前後の軌跡から中央値0.85画素（95%点3.4画素）。既存の注釈は同じ確認で0.24画素（95%点2.1画素）。
- 選手の枠が欠けた424人・コマのうち、306件を補い、118件は体がほぼ画面の外だった。
- 既存の注釈を無作為に抜き出して確認した（seed 5086）。球は120件中118件が球の上にあり、2件は5–6画素ずれていた。選手は84件中82件が体に合い、2件は画面端の手足だけだった。
- 補完と確認は、いずれもAIエージェントが映像を見て行った。人による再確認はしていない。
- **注釈の選手の枠はDINOの検出から作られている。** 既存の枠でのDINOの検出率は100%になり、DINOに有利に働く。主条件を3Dの枠にしたのはこのため。

### 3Dの身体から作った選手の枠（`pseudo_boxes.py`）

- 3クリップは、#4891 が復元したSMPL-Xの身体（`e028/teacher-v5/placed`、manifest の SHA-256 先頭 `3a47867b`、59.94 Hz）の全頂点を、収録ごとの共有校正（レンズの歪みとカメラ間の時刻差を含む）で投影し、外接枠を画面で切り取った。
- `video_000/clip_000` は #4891 の対象外。標準パイプライン（#931）の2D骨格を同じ共有校正で三角測量し直し（再投影誤差の中央値0.9–1.5画素）、同じ復元の身体を17関節へ剛体で合わせた。この合わせ方を `video_000/clip_007` と `video_002/clip_013` にも当てると、姿勢を測定したコマでは #4891 の配置との IoU が中央値0.90–0.97、1%点でも0.64以上だった。
- 身体が採用されなかったコマ（採点する枠の2,419件、11.7%。主に奥の選手の左右が決まらないコマ）は、姿勢を前後から補間し、位置はそのコマの測定を使った。このうち274件は位置も測れず、位置または枠全体を前後から補間した（多くは `video_000/clip_007` の奥の選手）。
- **正解の誤差**　注釈の枠との一致率（IoU 0.5以上）は全体98.8%、手前99.5%、奥98.1%。無作為に選んだ40枠（奥20・手前20、seed 5086）を映像に重ね、全て本人の上にあることを確かめた。一致しないコマは、注釈の枠が後ろの人やベンチまで囲む、伸ばした腕を落とす場合と、3Dの補間した姿勢が足や頭を落とす場合の両方がある。
- 投影した枠は髪・靴・服を含まず、注釈の枠より各辺で身長の0–7%（中央値）小さい。そのため、奥側の小さい枠ではIoU 0.5に届きにくく、奥側の検出率は注釈の枠での値より低い（YOLOv8x 1280で1.1、640で2.1、DINO 2.3、RF-DETR-L 3.5ポイント。IoU 0.3以上にすると、差は+0.1–+1.5ポイント）。4条件の順位は、どの正解・IoUでも奥側で変わらない。
- **手前側は正解の精度の上限に達している。** 注釈の枠でも3Dの枠との一致率は99.5%なので、手前側の99.2–99.5%の差はモデルの差を表さない。
- **独立性の限界**　3Dの元になる2D骨格も、DINOの検出とViTPose-Hから作られている。ただし、1台で検出漏れがあっても他の2台か前後のコマから枠ができるため、DINOの見逃しも見逃しとして数えられる。注釈の枠で見たDINOの見逃し226件は、全て3Dの枠がある。

カメラ条件の表の球径は、#933 のピンホール校正からの計算値。レンズの歪みを含む共有校正で計算し直しても、差は奥のベースラインで0.03画素、手前で0.09画素以内だった。

## 重みと設定

| モデル | 重み（SHA-256の先頭） | 学習 | 入力 | しきい値 |
|---|---|---|---|---|
| TrackNet V2 | `f9995157`（WASB-SBDT 配布） | TrackNetのテニス映像 game1–7 | 3枚、512×288 | 0.5 |
| WASB | `9d391239`（公式） | 同上 | 3枚、512×288 | 0.5 |
| TOTNet | `36caadd2`（公式） | 同じ映像の game1–8 | 5枚、512×288 | なし（常に最大点） |
| YOLOv8x | `c4d5a3f0`（公式） | COCO | 長辺640（既定）と1280 | 0.30、NMS 0.7 |
| DINO Swin-L | `e61688af`（公式） | COCO | 短辺800・長辺1333以下 | 0.30 |
| RF-DETR-L | `0f4e20e1`（公式） | COCO | 704×704 | 0.30 |

どの重みも本実験の映像では学習・調整していない。配布元は [WASB-SBDT](https://github.com/nttcom/WASB-SBDT) `923462cac` と [TOTNet](https://github.com/AugustRushG/TOTNet) `8a757f633`。ボールの学習映像は1280×720・30 fpsの放送映像。

## 再現

`MIRROR` は共有データの置き場所、`DATA` はその中の `archive/tennis-recordings/processed/meiji_3cam/dataset`、`OUT` は出力先、`E028` は #4891 の3Dの置き場所、`CKPT` は `ckpt/`。GPUの処理はtraining queueから投入した。

```bash
run=knowledge/runs/run-i5086-2d-limits; export PYTHONPATH=$PWD
.venv/bin/python $run/predict_ball.py --source meiji --data $DATA --external $OUT/external --output $OUT/predictions --models tracknetv2 wasb
.venv/bin/python $run/predict_ball.py --source meiji --data $DATA --external $OUT/external --output $OUT/predictions --models totnet --half
bash $run/ball_variants.sh $DATA $OUT/external $OUT/predictions
bash $run/people.sh $DATA $PWD $OUT people "yolov8x-640 yolov8x-1280 rfdetr-l"
.venv/bin/python $run/score_ball.py --mirror $MIRROR --predictions $OUT/predictions --output $OUT/score_ball.json
for clip in video_000/clip_000 video_000/clip_007 video_001/clip_001 video_002/clip_013; do
  .venv/bin/python $run/pseudo_boxes.py --mirror $MIRROR --reconstruction $E028 --checkpoints $CKPT --output $OUT/pseudo_boxes --clip $clip
done
.venv/bin/python $run/score_people.py --mirror $MIRROR --predictions $OUT/people --reconstruction $OUT/pseudo_boxes --output $OUT/people_3d.json
.venv/bin/python $run/score_people.py --mirror $MIRROR --predictions $OUT/people --reconstruction $OUT/pseudo_boxes --iou 0.3 --output $OUT/people_3d_iou30.json
.venv/bin/python $run/score_people.py --mirror $MIRROR --predictions $OUT/people --output $OUT/people_labels.json
.venv/bin/python $run/figures.py --scores $OUT/score_ball.json --output $OUT/figures
.venv/bin/python $run/tables.py --results $OUT
.venv/bin/python -m pytest $run/test_scores.py
```

DINOは保存済みの全コマの検出（`i964-fullframe-r6-20260929`）を採点した。同じ重みで10コマおきに推論し直し、4,060枠が全て一致した（座標の差は最大0.0005画素）。人が写る切り出し図は、公開リポジトリには置かず `OUT/figures` に残した。

`ball_variants.sh` の最後の条件（TOTNet、モデル入力の縦720）は、映像の先読みがメモリを圧迫したため一度止め、先読みを減らして同じ引数で投入し直した。先読みの本数は予測に影響しない。
