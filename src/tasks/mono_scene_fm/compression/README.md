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
| [devices.py](devices.py) | 同じ方式が、CPU と GPU で同じビットになるか |
| [fixed.py](fixed.py) | **固定した旧 C の評価（A100 のジョブ）。** 001 の val を 1 度だけ読み、方式ごとに同じ初期ノイズで生成する。元の特徴（Q0）は 2 回流し、旧 C の保存済みの結果とも比べる |
| [probes.py](probes.py) | その中の、各層の注意の出力の差と、描き直しの差 `F′−F` の変わり方 |
| [fixed_tables.py](fixed_tables.py) | その結果を、E037 の採用の線と並べる（CPU だけ） |

非有限値、FP16 に入らない刻み、知らない方式の名前、壊れたファイルは、どれも例外で止まる。元の BF16 は読むだけ。

## 固定したモデルの評価

```bash
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e037 fixed 学習のRUN 予測のRUN 推定のRUN 方式...
.venv/bin/python -m src.tasks.mono_scene_fm.compression.fixed_tables ジョブのresult-files --output 新しいフォルダー
```

- Q0 は自動で入る。非可逆は 2 つまで。可逆は生成せず、全部の視点でビットの一致だけを見る。
- 予測のRUN・推定のRUN は、同じ重みの前の評価（LSF 4976 と 4979）。同じ生成になるはずの Q0 がこれと離れたら、最初の視点で止まる。
- 全部のステップの推定は、サーバーのジョブのフォルダーの `estimates/方式/生成/match_001/` に残る。ほかは Drive へ送る。
- Qc を使う時は、`steps.safetensors` をサーバーの `cache/e037-steps.safetensors` に置く（中身は SHA-256 で確かめる）。
