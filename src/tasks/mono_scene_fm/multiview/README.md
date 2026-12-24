# 明治3カメラの共有校正と球の3D

固定した3台の収録（`meiji_3cam`、57クリップ）から、収録ごとに1組のカメラと時刻のずれを求め、
欠測つきの球の3Dを作る。元データは読むだけで、注釈・動画は SHA-256 を照合する。
結果の数字と限界は [E028](../../../../knowledge/research/4891-qwen4-fm/experiments/E028.md) にまとめた。

```bash
run() { .venv/bin/python -m src.tasks.mono_scene_fm.multiview.build "$1" --root "$DATA" --work "$WORK" "${@:2}"; }
run stills               # 各動画の中央値画像（動画ごとに再開できる）
run paint                # コートの白線の位置
run check                # 当てはめに使わないクリップ・収録・線での誤差（組ごとに再開できる）
run publish --output "$OUT"   # 全クリップで当てはめ直し、版を作る（上書きしない）
```

`DATA` は `data/` と `archive/` を持つ保管場所の根、`WORK` は作業場所。CPU だけで動く。

| ファイル | 役割 |
|---|---|
| `source.py` | クリップ、元動画での開始フレーム、`observed` の球だけを読む |
| `lens.py` | cam0 は魚眼、cam1・cam2 は放射歪みの2項レンズ |
| `paint.py`・`observe.py` | 中央値画像の白線を測る。初期値だけに手動のコート点を使う |
| `solve.py` | 球の再投影と白線の距離を同時に小さくするカメラと時刻（ずれ＋一定の進み） |
| `ball3d.py` | 既存の `triangulate_points` による3Dと無効の理由 |
| `validate.py`・`checks.py`・`report.py` | 交差検証、保存校正との比較、バウンド・重力・ネットの確認 |

## 座標と時刻

世界はネット中央の地面が原点、X が横、Y が縦、Z が上（m）。cam0・cam1 は Y 負側、cam2 は正側にある。
尺度と向きはコートの白線だけが決めるので、線が足りないときは例外で止まる。
画素は 1920×1080 の元画像。**歪みがあるため、`K,R,t` だけの投影では合わない**（cam0 で特に大きい）。

cam0 の元動画フレーム `n` のとき、カメラ `c` は `n + offset + rate × (n − origin)` を写す。
2D は隣り合う `observed` の2コマの間だけを線形に読み、欠けたコマをまたがない。

## 公開する版

`calibration.json`（収録・カメラ別）、`validation.json`、`paint.npz`、`overlays/`、クリップ別の NPZ と `manifest.json`。
NPZ の先頭の軸は時刻の基準にしたカメラ `B`（そのカメラのフレーム番号 `F` が行）、`V` は視点。

| キー | dtype・shape | 意味 |
|---|---|---|
| `ball_3d`, `valid` | float32 [B,F,3], bool [B,F] | 位置（m）と有効。無効な行は 0 |
| `reason` | uint8 [B,F] | 無効の理由。番号は manifest の `reasons` |
| `observed`, `used` | bool [B,V,F] | その時刻に2Dがある視点、位置の計算に使った視点 |
| `reprojection_px` | float32 [B,V,F] | 元画像での再投影誤差。位置か2Dがなければ NaN |
| `view_frame` | float64 [B,V,F] | 各視点のクリップ内フレーム（小数） |
| `raw_frame` | int64 [V,F] | 元動画のフレーム番号 |
