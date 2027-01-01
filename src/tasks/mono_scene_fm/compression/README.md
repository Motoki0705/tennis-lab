# 特徴キャッシュの圧縮

ViT-B の特徴（BF16 `[T,28,48,768]`）を小さくする方式の比較。候補・標本・決め方・結果は [E037](../../../../knowledge/research/4891-qwen4-fm/experiments/E037.md)。学習で使えるのは、E037 の規則で残った Q1 と Q2 だけ（`schemes.kept`）。採る方式が決まったら、ほかの方式を消す。

| ファイル | 役割 |
|---|---|
| [schemes.py](schemes.py) | 非可逆の 16 方式。組の分け方と、組の符号化を分けて書いてある |
| [lossless.py](lossless.py) | 可逆の 24 通り（zstd・LZ4、バイトの並べ方、時間の差） |
| [restored.py](restored.py) | `restored(方式の名前, BF16 の格子)` → 復号した BF16 の格子。固定したモデルの評価に使う |
| [store.py](store.py) | 1 視点 1 ファイル（safetensors）。方式・形・元の SHA-256・共通の定数の SHA-256 が合わなければ止まる |
| [regions.py](regions.py) | 球・手元・打球・バウンド・遮蔽・背景のトークン。教師の 3D の投影から決める |
| [measure.py](measure.py)、[tables.py](tables.py) | 標本の誤差と実ファイルの大きさ、その集計 |
| [speed.py](speed.py) | 復号の速さ（CPU のスレッド数ごと、GPU） |
| [stream.py](stream.py) | 学習と同じ先読みの経路で、符号が 1 更新をどれだけ延ばすか |
| [cache.py](cache.py) | 学習用の全例を、1 つの方式の符号にした版を作る・開く |
| [packed.py](packed.py) | 符号のファイルの中の並びと、GPU 上での復号 |

## 学習で使う

符号にするのは学習の 1,280 例（元と反転）だけ。検証と評価は、いつも BF16 を読む。

```bash
# cpu キュー。--cpus 8 --mem 32G。469 GB を読んで 249 GB を書く。同じコマンドで続きから進む
bash src/tasks/mono_scene_fm/scripts/meiji/packed_grids.sh Q2 8
```

- 置き場は `/hpc_share/$USER/main-4891/cache/mono-grids-<方式>-v1`。読みと書きの合計を 150 MB/s までに抑え、書いた分もページキャッシュに残さない。
- 1 例ごとに、元のファイルと符号の SHA-256、読み・照合・符号化・書きの秒を `meta.json` に残す。
- 書いた後の読み直しはしない。符号は、RAM に置く時も更新の前に読む時も、毎回 SHA-256 を照合する。
- 学習は設定の `grids`（`BF16`・`Q1`・`Q2`）で選ぶ。符号は RAM・バッファ・GPU への転送まで符号のまま先読みし、更新の直前に、更新と同じストリームで BF16 に戻す。転送用のストリームで前の更新と並べて復号すると、その更新が復号の時間より大きく延びる。
- 方式・定数・元の版の manifest・元のファイルの SHA-256 のどれかが違えば止まる。BF16 に切り替えて続けることはない。checkpoint も、どの符号で学習したかを持つ。

非有限値、FP16 に入らない刻み、知らない方式の名前、壊れたファイルは、どれも例外で止まる。元の BF16 は読むだけ。
