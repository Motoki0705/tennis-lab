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
| [short.py](short.py) | **短い学習の比較（A100 のジョブ）。** BF16・抽選の seed だけ違う BF16・1 つの方式を、同じ例・同じ初期重みで同時に学習し、区間ごとに 001 の val で評価する |
| [short_tables.py](short_tables.py) | その結果を、E037 の短い学習の線と並べる（CPU だけ） |

非有限値、FP16 に入らない刻み、知らない方式の名前、壊れたファイルは、どれも例外で止まる。元の BF16 は読むだけ。

## 固定したモデルの評価

```bash
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e037 fixed 学習のRUN 予測のRUN 推定のRUN 方式...
.venv/bin/python -m src.tasks.mono_scene_fm.compression.fixed_tables ジョブのresult-files --output 新しいフォルダー
```

- Q0 は自動で入る。非可逆は 2 つまで。可逆は生成せず、全部の視点でビットの一致だけを見る。
- 予測のRUN・推定のRUN は、同じ重みの前の評価（LSF 4976 と 4979）。同じ生成になるはずの Q0 がこれと離れたら、最初の視点で止まる。
- 全部のステップの推定は、サーバーのジョブのフォルダーの `estimates/方式/生成/match_001/` に残る。ほかは Drive へ送る。
- **006 での報告**は、決めた 1 つの方式だけを流す。Q0 は始めの 1 視点だけ流し直し、保存済みの推定とビット一致でなければ止まる。採点には、その推定のRUN の `result-files`（両方の生成の `match_006/views.json` と `summary.json`）が要る。001 の線は並べるだけで、合否は出さない。

```bash
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e037 held-out 学習のRUN 予測のRUN 推定のRUN 方式
.venv/bin/python -m src.tasks.mono_scene_fm.compression.fixed_tables ジョブのresult-files --stored 推定のRUNのresult-files --output 新しいフォルダー
```

- Qc を使う時は、`steps.safetensors` をサーバーの `cache/e037-steps.safetensors` に置く（中身は SHA-256 で確かめる）。

## 短い学習の比較

```bash
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e037 short 学習のRUN 方式 [読みの上限MB/s]
.venv/bin/python -m src.tasks.mono_scene_fm.compression.short_tables ジョブのresult-files --output 新しいフォルダー
```

区間・判定の決め方は [E037](../../../../knowledge/research/4891-qwen4-fm/experiments/E037.md#短い学習の細部)。

- **更新は旧 C の学習と同じコード**（`selfcorrect/run.py` の `updates`）。3 本の違いは、`Learner` の `reads`（読む特徴）と `plan`（抽選）だけ。方式の復号は、更新のたびに GPU で行う。変換したファイルと、その読み込みは使わない。
- **元になる物**: 旧 C の 40,000 更新目の重み（`kept-checkpoints/`）と、旧 C の `metrics.jsonl`。どちらも SHA-256 で確かめる。(a) の最初の更新が旧 C の記録と合わなければ止まる。
- **始めの数分で、区間 2 の更新を 2 つ試して捨てる。** 1 つ目は区間 2 の最初の更新で、旧 C の記録と合わなければ止まる。2 つ目は、描き直す更新のうち一番長い物で、動く事と GPU メモリーの最大を見る。行は `rehearsal.jsonl`、メモリーは `summary.json` の `rehearsal`。区間 2 の始めの照合は、その時にもう一度行う。
- 読みの上限は、ジョブの全部の読みの合計。既定は 150 MB/s。
- 区間 1 → 保存 → 評価 → 区間 2 の順。判定に使う生成を、参考の生成（方式で学習した重みで BF16 を読む）より先に終える。途中で止まっても、終わった区間は `short_tables` で読める。
- 出る物: `区間/本/metrics.jsonl`（更新ごとの学習の損失・勾配・重みの離れ方）、`区間/val.jsonl`（001 の val の損失、生の重み）、`区間/本/生成/`（予測と誤差）。区間の終わりの EMA の重みは、サーバーのジョブのフォルダーの `weights/` に残る。
