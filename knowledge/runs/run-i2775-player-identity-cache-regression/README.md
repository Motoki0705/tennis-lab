# 明治4カメラ固定キャッシュによる選手ID連結の回帰確認

実装 HEAD は `ac08d5cbd5e62feac9736652b896f1346c0e56e9`。#2746 の
`meiji_4cam/video_000` 69クリップと `clip_002` アンカーを用いた。dev と test は凍結済みの
34クリップずつをアンカーから独立に実行した。純粋トラックだけを指標に含めた。

| プリセット | dev / test Pair F1 | test FMR | 脱落させた未登録IDの誤受入 | 全69クリップの連結 CPU ms |
| --- | --- | --- | --- | ---: |
| `match_default` | 1.000 / 1.000 | 0 | — | 20.398 |
| `open_set_safe` | 0.882192 / 0.854701 | 0 | dev 0/136、test 0/135 | 14.123 |
| `match_high_occlusion` | 0.985075 / 0.969711 | 0 | — | 82.437 |

既定プリセットのギャラリーは dev と test で各28件を更新し、誤更新は各0件だった。
全69クリップの記述子集約は CLIP 31.848 ms、KPR 78.316 ms。
既定では集約と連結の CPU 時間の合計が 52.246 ms だった。各値は既に読み込んだ配列を使った1回の
プロセス CPU 時間で、NPZ の読出し、ハッシュ照合、サイドカーの書出し時間は別工程にあたる。
各プリセットで全69クリップの出力を書き出し、`load_player_identity_sidecars` による
2サイドカーの照合を通した。入力と出力の SHA-256 は [metrics.json](metrics.json) にある。

## 再現

`CACHE_DIR` に #2746 の `clip_reid_cache.npz`、`kpr_cache.npz`、`clip_reid_manifest.json` がある
ディレクトリを指定する。計測時は元の研究 worktree のキャッシュを直接参照した。
リポジトリのルートで実行する。記録と実装が別の worktree にある場合は、実装 HEAD の checkout を
カレントディレクトリにし、記録 worktree の `repro.sh` を絶対パスで指定する。
キャッシュの欠落、SHA-256 の不一致、指標の回帰は非ゼロ終了になる。

```bash
bash knowledge/runs/run-i2775-player-identity-cache-regression/repro.sh \
  "$CACHE_DIR" outputs/i2775_cache_regression_ac08d5cbd
```

静的キャッシュと固定 GT の移植回帰を検証した。CLIP の入力には研究時のキーポイント由来 crop と
ぼけ量が含まれる。本番の保存済み検出箱特徴は抽出条件が異なる。合成ストアでは
v4 から v5 へ昇格した全非 identity 配列の NPY バイト列とローカル ID の交換を検証した。
GPU 再推論は実施範囲外だった。
