# 予測した場面を映像へ描き直す（E035・E038）

描いた映像を、凍結した V-JEPA 2.1 ViT-B/16 でもう一度読み、その特徴をモデルへ返す。

| ファイル | 役割 |
|---|---|
| [flip.py](flip.py) | 左右反転。表・教師・画素と、反転した train の入力 `MirroredInputs` |
| [body.py](body.py) | 選手の SMPL-X の全頂点。置き方は [evaluation/body.py](../evaluation/body.py) と同じ |
| [raster.py](raster.py) | 画素ごとに一番手前の選手。`CudaRasterizer`（nvdiffrast）と `TorchRasterizer` |
| [scene.py](scene.py) | `DrawnScene` と `Redraw`。選手の色・不透明度と球の輪の値もここ |
| [marks.py](marks.py) | 予測したイベントの印と、打者の輪郭。`Marks` と、見た目の値 `LOOK` |
| [samples.py](samples.py) | 印と輪郭の案を並べた 1 枚。合成のコートと体のモデルだけで描く |
| [film.py](film.py) | 全視点の映像の可逆の版と、更新の順の先読み |
| [windows.py](windows.py) | エンコーダーの窓の長さとずらしの比較 |
| [bench.py](bench.py)・[timing.py](timing.py) | 項目ごとに JSON を残す計時。失敗した項目があっても次へ進み、最後に失敗で終わる |

## 呼び方

```python
redraw = Redraw(backbone("vjepab"), encoder, bodies, rasterizer)
grid = redraw(DrawnScene.of(scene, slots), Camera(K, R, t), frames, slots)
```

`frames` は元の映像 `[T,448,768,3]`（uint8、GPU）で、書き換えない。返り値は BF16 の
`[ceil(T/2),28,48,768]`（GPU、勾配なし）。窓・前処理・精度は保存した特徴と同じ関数を通る。

- 色はスロットの番号で決まる（赤・緑・青・黄）。空のスロットは描かず、ほかの色も変わらない。
- 重なった所は手前の選手だけ。球の輪は一番上に描き、輪の内側の画素は変えない。
- 頂点が1つでもカメラから 0.5〜200 m の外にある選手は、その時刻だけ描かない。球も 0.5 m より手前なら描かない。
- 画面の外の部分は切れる。値が有限でない、人数が `slots` と違う、形や型が違うときは例外で止まる。

## イベントと打者

```python
marks = Marks.of(logits, hitter)  # 同じ予測の [T,3]（打球・バウンド・ネット）と [T,P] のスコア
grid = redraw(DrawnScene.of(scene, slots), Camera(K, R, t), frames, slots, marks)
```

`marks` を渡さなければ、E035 と 1 画素も変わらない。確率が 0 の印も、画素を変えない。

- **イベント**: 球の輪の外側に、種類ごとの場所と色で塗る。3 つが同時でも重ならない。球が輪を持たない時刻は描かない。
- **打者**: `p_hit · q` に応じて、体の輪郭に線を引く。輪郭は、見えている所だけ。手前の選手に隠れた所と、その選手との境目には引かない。
  どちらが手前かは、骨盤の奥行きで決める。
- 濃さは確率に比例し、100 分の 1 の単位に丸める。しきい値もピークの抽出もない。球と球の輪の画素は、どちらも変えない。
- 確率は予測から作る。教師を渡す引数はない。0〜1 を外れた値と、`p_hit` を掛けていない `q` は、例外で止まる。

**見た目（`marks.LOOK`）はまだ決まっていない。** 案は次の 1 枚に並べる。E038 の設定では `undecided` に載せる。

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.redraw.samples \
    --checkpoints ckpt --output outputs/mono_scene_fm/redraw/marks.png
```

## 特徴の版

| 版 | 視点 | 投入 |
|---|---|---|
| `allmatch-vitb21-v1` | 795 | `submit.sh submit e035 vjepab` |
| `allmatch-vitb21-flip-v1` | train 640 を反転 | `submit.sh submit e035 vjepab-mirrored`（上の版の後） |

重みは [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) の `vjepa2_1_vitb_dist_vitG_384.pt`。
公式の読み込みと同じく `ema_encoder` を使い、最後の層の正規化の後の値を保存する。位置は RoPE だけで、学習した位置の表はない。

## 窓の選び方

**結果は 32/24**（[数値](../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md#映像の特徴の窓)）。値は [backbones.py](../features/backbones.py) の `CHUNKS`・`STRIDES`
にあり、抽出と `Redraw` の両方が読む。下の決め方は、ジョブを流す前に書いた（2026-12-29）。

64 フレームの窓を 32 フレームずつずらす形（64/32）は、1視点の符号化に平均 5.81 秒、1更新に 3.5 秒かかる。注意の計算は
トークン数の2乗で増えるので、窓を短くする。[windows.py](windows.py) が train の5視点（最短、中央、match_001・002 の
中央、4人で最長）で比べる。教師の場面を描くだけで、学習はせず、予測の誤差は見ない。

| 見るもの | 値 | 条件 |
|---|---|---|
| 時間 | 0.6 ×（符号化＋描画）。全 train 視点の平均に直す | 1更新 2.0 秒以下 |
| 描いた物の見え方 | 描く前後の特徴の差の大きさ。選手・球の格子を、ほかの格子で割る | 64/32 の 8 割以上 |
| 継ぎ目 | 同じ時刻に隣の窓が出す特徴との差。同じ窓の中で1つ隣の格子との差で割る。選手・球の格子 | 1 以下。64/32 が 0.8 を超える時は、その 1.25 倍まで |

選手と球の両方で3つの条件を満たすもののうち、**32/24 → 32/16 → 48/32 → 64/48 → 16/8** の順で最初のものを使う。1つも
満たさなければ、ここでは選ばずに人が決める。64/32 への近さ（cos）は正解への近さではないので、報告だけにする。

32 フレームを先にする理由は、このエンコーダーの学習にある。蒸留は 16 フレーム・256 px で長く、最後に 64 フレーム・384 px で
仕上げている（どちらも 4 fps。[論文](https://arxiv.org/abs/2603.14482)の 2.3.6 と付録 A・B、公式の
`configs/train_2_1/vitb16`）。仕上げの1本は 18,432 トークンで、この映像（448×768）では 32 フレームの 21,504 が一番近い。
64 フレームは 43,008、16 フレームは 10,752。著者も 384 px の評価では 16・32 フレームを使う（付録 C）。30 Hz の映像は
どの窓でも学習時の 4 fps と違う。

端の窓は、どの設定でも窓いっぱいの長さにして、クリップの端にそろえる。

## 映像の可逆の版

[film.py](film.py) の `allmatch-frames-768-v1` は、抽出と同じ復号・縮小で作った 768×448・30 Hz の RGB を、可逆で1度だけ保存したもの。
1フレーム前との差を zstd（段 9）で縮める。差を戻す足し算は使う側の GPU でする。書く前に、全画素が元に戻ることを確かめる。

| 形式（実データ、1コア） | 元の RGB に対する大きさ | 復号 |
|---|---|---|
| 差分＋zstd 9 | 1/4.5 | 約 1 ms/フレーム |
| x264 可逆 RGB（veryfast） | 1/4.4 | 26〜29 ms |
| FFV1 | 1/4.1〜4.5 | 34〜41 ms |
| x265 可逆 | 1/4.1〜4.3 | 31〜33 ms |
| 元の mp4 の復号と縮小 | – | 約 25 ms |

```bash
# cpu キュー。--cpus 8 --mem 48G。1視点ごとに書き、同じコマンドで続きから進む
bash src/tasks/mono_scene_fm/scripts/meiji/e035_frames.sh 8
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh submit e035 film  # GPU で戻した画素を元の動画と比べる
```

特徴の抽出（`vjepab`）も、動画ではなくこの版を読む。

`Film` は、更新の順に2視点先まで読む。RAM は最大 2.7 GB（展開用の 1.22 GB が2つと、圧縮したままの1本）。`training/disk.py` の `SharedDisk` を通すので、読み出しの上限と見張りは特徴と共通。

## 左右反転

世界の x と画素の列 `767 - u` を裏返す。`R' = M R M`、`t' = M t` なので `R'` は回転のまま。関節は左右を入れ替え、
ダブルスのスロットは同じ側の2人を入れ替える。形（β）と大きさは変えない。SMPL-X の関節の位置は元から少し
左右非対称なので、反転後の関節は鏡像から平均 17 mm（画面で中央値 0.26 px、最大 5.3 px）ずれる。

## サーバーでの準備と計時

```bash
bash src/tasks/mono_scene_fm/scripts/meiji/prepare_features.sh vjepab      # 重み 1.7 GB
bash src/tasks/mono_scene_fm/scripts/meiji/prepare_features.sh nvdiffrast  # 作業ルートの cache へビルド
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh submit e035 timing
```

nvdiffrast 0.4.0 は NVIDIA Source Code License で、使えるのは研究と評価だけ。repo には入れず、venv にも入れない。
