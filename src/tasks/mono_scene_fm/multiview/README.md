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
| `events.py` | 球の3Dだけから、サーブ・打点・バウンド・ネットの候補とコマの範囲を出す |
| `rally.py` | シングルスのルールで、フォールトと最後の接触を決める。次のサーブの位置と矛盾しないかも確かめる |
| `toss.py` | サーブ前の放物線から、トスが手から離れるコマを見積もる |
| `propose.py` | 上の3つをまとめ、人が確かめる一覧を作る |
| `sheets.py`・`review.py` | 1つの問いごとに、球を追って切り抜いたコマを番号つきで並べた画像を作る |
| `page.py`・`page.html` | AI の答えと画像から、本人が確かめる画面のフォルダを作る（公開はしない） |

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

## プレー中の区間の案

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.multiview.propose --balls "$BALLS" --output "$OUT"
```

`BALLS` は上の球の版。**出力は案で、注釈ではない**（`manifest.json` の `status` は `proposal`）。コマはすべて cam0 のクリップ内。
区間はトスのリリースから最後の `in_point` の接触までで、`contact_runs` が同じ区間を返すことを確かめてから書き出す。

| ファイル | 内容 |
|---|---|
| `points.json` | サーブ1本ごとのリリース・最後の接触・終わり方・フォールト・1本目か2本目か |
| `events.json` | クリップ別の接触。`seen_between` は球が見えた前後のコマ、`doubts` は疑う理由（意味は `rally.py`） |
| `review.json` | 人が確かめる項目。見るカメラ、コマの範囲（cam0 と各カメラ）、案、`clear`（案の根拠がそろっているか） |

下手のサーブは見つけられない。サーブが見つからないクリップは `manifest.json` の `excluded` に出る。

## 画像での見直しと確認の画面

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.multiview.review --root "$DATA" --balls "$BALLS" --proposal "$OUT" --output "$SHEETS"
.venv/bin/python -m src.tasks.mono_scene_fm.multiview.page --proposal "$OUT" --answers "$ANSWERS" --sheets "$SHEETS" --output "$PAGE"
```

`review` は項目ごとに再開できる。放物線が見えないトスは `--centres` で中央のコマを、手が隠れるトスは `--also` で別のカメラを渡す。
標準の画像で決められない項目は、`--plan` のファイルにカメラ・コマ・幅を書いて足す。

`ANSWERS` は AI の答え。案の版は変えず、別のフォルダに置く。

| ファイル | 内容 |
|---|---|
| `release.jsonl`・`end.jsonl` | 1行1答えで追記する。同じ `key` は最後の行が有効。`calculated`（計算の案）、`ai`、`verdict`（`frame`・`before_clip`・`cannot_tell`）、`conf`（2 はっきり見える、1 迷う、0 決められない）、`reason` |
| `decided.json` | 本人に聞かない終わりと、その理由 |
| `choices.json` | 終わりの項目に足す選択肢（例: 入っていた場合のコマ） |

画面はトス全件と、疑いが残る終わりだけを、確かめる必要の高い順に並べる（順番の規則は `page.rank`）。
答えは `reviews_e028_meiji3_v1` に入り、計算の案・AI の案・本人の答えが別々の欄に残る。
