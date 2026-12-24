# 凍結 V-JEPA の特徴からボールを読む

保存済みの V-JEPA 2.1 ViT-G の特徴だけを入力に、小さなデコーダを学習し、30 Hz の各コマで1点を答える（#4894 の E002）。
V-JEPA 自体は動かさない。採点は[1コマ1点の方式比較](../evaluation/top_point/README.md)で行う。

| ファイル | 役割 |
|---|---|
| `grid.py` | 元画像の px・heatmap のマス・2コマの組の対応 |
| `features.py` | 特徴の版・SHA-256・形・コマ番号の照合と読み込み |
| `targets.py` | `observed` の点だけの教師 |
| `mixing.py` | 読む順番、メモリ上の混合バッファ、必要メモリの確認 |
| `decoder.py` | LayerNorm → `DPTDecoder` → 2枚の heatmap、重みの保存と復元 |
| `training.py` / `inference.py` | 固定更新数の学習と試走 / しきい値なしの最上位1点 |
| `train_cli.py` / `predict_cli.py` / `command_paths.py` | 下のコマンドの入口とパスの確認 |
| [fusion/](fusion/README.md) | 追加学習した X3D/CSN＋DPT の CNN の特徴に、V-JEPA の特徴を足す比較（E006） |

## 決まりごと

- **組**：1時刻は 30 Hz の2コマ。コマ番号は #4891 の入力表の `frame` で決まり、元動画の1つおきではない。奇数長の最後は1コマだけで、2枚目の予測は捨てる。
- **教師**：`observed` かつ画像内の点だけ。それ以外のコマは「不明」として損失から外し、「ボールなし」とは教えない。画像外の点の数は `run.json` に残る。
- **座標**：マス `i` は元画像の `[i, i+1) × 1920/192` 列を覆う。画素もマスも中心が整数。
- **特徴**：`manifest.json` の SHA-256 をコードに固定する。test の特徴は開かない。学習は大きなファイルを部分的に読むため、先に `verify` で全体を照合した記録が要る。推論は読んだ全体をその場で照合する。
- **混合**：毎更新、1視点の連続16時刻から教師のある時刻を読み、バッファの最も古いものと入れ替え、全体から抽選する。順番と抽選は seed と回数だけで決まり、読み込みの速さでは変わらない。
- **メモリ**：起動時に必要量を計算し、足りなければ停止する。バッファを自動で小さくしない。既定は 14.2 GB と予備 6 GiB。
- **使われない重み**：`DPTDecoder` の最深段の `skip_block`（295,168個、全体 3,291,586個のうち）は学習されない。
- **再開なし**：途中の checkpoint を保存しない。中断したら新しい出力先で最初から実行する。val は学習中に見ず、最後の重みを使う。

## 実行

パスはすべて絶対パス。既存の出力は上書きしない。`trial`・`fit`・推論は GPU を使うので training queue から実行する。

```bash
T="python -m src.tasks.ball_detection.scripts.train --stage vjepa"
IN="--features <m001-vjepa21-g-v1> --dataset <ball_detection/meiji> --timeline <match001-v1/inputs>"
$T verify --features <m001-vjepa21-g-v1> --output <verification.json>    # CPU。約125 GB を1回読む
$T trial $IN --verification <verification.json> --device cuda --seed 42 --stop-after-update 60 --output <dir>
$T fit $IN --verification <verification.json> --device cuda --seed 42 --output <dir>
python -m src.tasks.ball_detection.scripts.evaluate --mode vjepa $IN --device cuda \
  --checkpoint <dir>/decoder.pt --checkpoint-sha256 <summary.json の weights.sha256> --model <name> --output <dir>
```

更新数・学習率・バッファの大きさなどは `--help` の引数で変える。`trial` は `fit` と同じ順番・学習率で最初だけを実行し、重みを保存しない。

| 出力 | 内容 |
|---|---|
| `run.json` | 設定、データの件数、特徴と注釈の版、commit |
| `train.jsonl` | 更新ごとの損失、学習率、時間、データ待ち |
| `summary.json` | 秒/更新、データ待ちの割合、GPU メモリの最大値、充填時間、プロセス全体の時間。最後に書かれる |
| `decoder.pt` | `fit` の最後の重み |
