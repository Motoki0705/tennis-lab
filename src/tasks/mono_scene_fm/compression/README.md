# 特徴キャッシュの圧縮（比較用）

ViT-B の特徴（BF16 `[T,28,48,768]`）を小さくする方式の比較。候補・標本・決め方・結果は [E037](../../../../knowledge/research/4891-qwen4-fm/experiments/E037.md)。**学習の経路にはまだつないでいない。** 採る方式が決まったら、その方式だけを残して学習側へ移す。

| ファイル | 役割 |
|---|---|
| [schemes.py](schemes.py) | 非可逆の 16 方式。組の分け方と、組の符号化を分けて書いてある |
| [lossless.py](lossless.py) | 可逆の 24 通り（zstd・LZ4、バイトの並べ方、時間の差） |
| [restored.py](restored.py) | `restored(方式の名前, BF16 の格子)` → 復号した BF16 の格子。固定したモデルの評価に使う |
| [store.py](store.py) | 1 視点 1 ファイル（safetensors）。方式・形・元の SHA-256・共通の定数の SHA-256 が合わなければ止まる |
| [regions.py](regions.py) | 球・手元・打球・バウンド・遮蔽・背景のトークン。教師の 3D の投影から決める |
| [measure.py](measure.py)、[tables.py](tables.py) | 標本の誤差と実ファイルの大きさ、その集計 |
| [speed.py](speed.py) | 復号の速さ（CPU のスレッド数ごと、GPU） |

非有限値、FP16 に入らない刻み、知らない方式の名前、壊れたファイルは、どれも例外で止まる。元の BF16 は読むだけ。
