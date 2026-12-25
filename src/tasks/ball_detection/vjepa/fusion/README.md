# CNN の特徴に凍結 V-JEPA の特徴を足す

追加学習した X3D/CSN＋DPT の CNN を凍結し、同じデコーダを「CNN の特徴だけ」と「CNN＋V-JEPA」で同時に学習して比べる（#4894 の E006）。
2つの違いは、V-JEPA の入力とその射影だけ。採点は[1コマ1点の方式比較](../../evaluation/top_point/README.md)で行う。

| ファイル | 役割 |
|---|---|
| `cnn.py` | 凍結 CNN。各コマの特徴を、scene 推論と同じ窓から取る |
| `data.py` | 教師・V-JEPA の組・画像の照合と読み込み、2種類の特徴を並べた混合バッファ |
| `decoder.py` | 2つのデコーダ（`cnn`・`cnn-vjepa`）、V-JEPA の射影、重みの保存と復元 |
| `training.py` | 1つの処理で2つを別々に更新する学習、試走、更新数の規則 |
| `inference.py` | val の1回の推論で3つの予測を作る |
| `train_cli.py` / `predict_cli.py` | 下のコマンドの入口 |

特徴の照合・読む順番・混合は[親の `vjepa/`](../README.md) のものを使う。

## 決まりごと

- **始まり**：2つとも、追加学習した検出器のデコーダと head の重みで始める。射影の出口は 0 で始めるので、学習前の出力は2つとも元の検出器と同じ。
- **V-JEPA を足す所**：LayerNorm → 1×1 → GELU の後、CNN の `/16` と `/32` の段（1280×720 で 45×80 と 23×40）に足す。V-JEPA の1マスは約 27 px で、この2段の間にある。出口は組の1枚目用と2枚目用に分ける。
- **座標**：どちらの入力も画面全体の縮小。CNN の段のマス `i` は入力の画素 `stride × i` が中心なので、そこに当たる V-JEPA の位置を線形補間で読む。
- **時刻**：V-JEPA の1時刻は、#4891 の入力表の `frame` の2コマ。CNN は元の 59.94 fps の32コマ窓で動かし、各コマの特徴は、中心が最も近い窓（同じ距離なら早い方）から取る。窓は元動画のコマ番号から決める。
- **学習するコマ**：教師のあるコマだけを1枚ずつ抽選し、2つのデコーダに同じコマを渡す。教師のないコマは CNN の窓の入力には使うが、損失には入れない。
- **独立**：2つは学習する重みを共有せず、損失・勾配 clip・optimizer も別。射影はデコーダと別に clip するので、デコーダの規則は2つで同じ。
- **使われない重み**：学習する重みは CNN だけが 2,559,105個、CNN＋V-JEPA が 3,186,049個。どちらも[最深段の `skip_block`](../README.md#決まりごと)（295,168個）を含み、これは forward で使われず学習されない。
- **CNN の特徴は保存しない**：全教師コマで約 135 GB になる。その場で計算して V-JEPA と一緒に混合バッファに置き、何度も使う。
- **画像**：CUDA は nvJPEG（追加学習と同じ）、CPU は OpenCV。CPU は確認用。
- **照合の記録**：学習の前に、画像は `verify-images`、V-JEPA の特徴は[親の `verify`](../README.md#実行) で全体を照合した記録を作る。ファイルが変わると（ハードリンクの追加・削除でも）記録は使えなくなる。
- **対照**：`cnn-vjepa-other-clip` は、同じ重みに、同じカメラの次のクリップの V-JEPA を同じ時刻の番号で渡した予測。判定には使わない。

## 実行

パスはすべて絶対パス。既存の出力は上書きしない。`trial`・`fit`・推論は GPU を使うので training queue から実行する。
混雑する PC では、バッファからのコピーがスレッドの待ち合わせで大きく遅れるので、コマンドの先頭に `env OMP_NUM_THREADS=2` を付ける（計算の内容は変わらない。親の `vjepa` の学習も同じ）。

```bash
T="python -m src.tasks.ball_detection.scripts.train --stage vjepa_fusion"
IN="--features <m001-vjepa21-g-v1> --dataset <ball_detection/meiji> --timeline <match001-v1/inputs>"
CNN="--cnn <x3d-dpt-e003-sS.pt> --cnn-sha256 <sha>"
FIT="$IN $CNN --windows <windows-T32/train_T32.json> --image-verification <images.json> --verification <features.json> --device cuda --compile-mode default --seed S"
$T verify-images --windows <windows-T32/train_T32.json> --output <images.json>    # CPU。約17 GB を1回読む
$T trial $FIT --stop-after-update 40 --output <dir>
$T fit $FIT --updates <試走の updates_by_rule> --output <dir>
python -m src.tasks.ball_detection.scripts.evaluate --mode vjepa_fusion $IN $CNN --videos <matches/match_001/clips> \
  --checkpoint <dir>/arms.pt --checkpoint-sha256 <summary.json の weights.sha256> --model <name> --device cuda --compile-mode default --output <dir>
```

| 出力 | 内容 |
|---|---|
| `run.json` / `train.jsonl` | 設定・データの件数・版・commit / 更新ごとの2つの損失、勾配、時間 |
| `summary.json` | 秒/更新、データ待ち・CNN・混合の割合、GPU メモリの最大値。`trial` では下の更新数も。最後に書かれる |
| `arms.pt` | `fit` の最後の2つのデコーダの重み。CNN は SHA-256 だけを持つ |
| 推論の `cnn`・`cnn-vjepa`・`cnn-vjepa-other-clip` | [共通の予測形式](../../evaluation/top_point/README.md#予測形式-ball_top_point_predictionsv1)のディレクトリ |

`trial` は、教師の1点を平均 `--uses-per-point` 回使う更新数（`updates_for_uses`）と、処理全体が `--run-seconds` 秒に収まる更新数（`updates_in_time`）を測った速さから計算し、小さい方を `updates_by_rule` に書く。
学習率の形は更新数に対する割合で決まる。
