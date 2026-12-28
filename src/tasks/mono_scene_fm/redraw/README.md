# 予測した場面を映像へ描き直す（E035）

描いた映像を、凍結した V-JEPA 2.1 ViT-B/16 でもう一度読み、その特徴をモデルへ返す。

| ファイル | 役割 |
|---|---|
| [flip.py](flip.py) | 左右反転。表・教師・画素と、反転した train の入力 `MirroredInputs` |
| [body.py](body.py) | 選手の SMPL-X の全頂点。置き方は [evaluation/body.py](../evaluation/body.py) と同じ |
| [raster.py](raster.py) | 画素ごとに一番手前の選手。`CudaRasterizer`（nvdiffrast）と `TorchRasterizer` |
| [scene.py](scene.py) | `DrawnScene` と `Redraw`。色・不透明度・輪の値もここ |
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

## 特徴の版

| 版 | 視点 | 投入 |
|---|---|---|
| `allmatch-vitb21-v1` | 795 | `submit.sh submit e035 vjepab` |
| `allmatch-vitb21-flip-v1` | train 640 を反転 | `submit.sh submit e035 vjepab-mirrored`（上の版の後） |

重みは [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) の `vjepa2_1_vitb_dist_vitG_384.pt`。
公式の読み込みと同じく `ema_encoder` を使い、最後の層の正規化の後の値を保存する。位置は RoPE だけで、学習した位置の表はない。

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
