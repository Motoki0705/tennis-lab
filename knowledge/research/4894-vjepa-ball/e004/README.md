# E004 ViT-L と窓の長さの読み取り試験：実行手順

[#4894](https://github.com/Motoki0705/tennis-lab/issues/4894) の E004 で使う入力・条件・コマンド。#4891 の E005 と同じ32例・同じ点・同じ計算で、ViT-G・64フレーム（対照）、ViT-L・64フレーム、ViT-L・32フレームを比べ、それぞれで2フレームの組の1枚目と2枚目も比べる。

## 置き場所

`knowledge/research/` に置けるのは Markdown だけ（`kg_validate.py` の検査）なので、駆動コードは `outputs/ball_detection/vjepa-ball/e004/driver/` に置いて実行し、同じ内容を Git の [`knowledge/runs/run-i4894-vitl-window-probe/driver/`](../../../runs/run-i4894-vitl-window-probe/driver/) に残す。`outputs/` は Git に入らない。コードは自分の置き場所から入出力の場所を決めるので、作り直すときは Git の写しを元の `driver/` に戻し、下の SHA-256 と照合してから使う。

| 場所（`outputs/ball_detection/vjepa-ball/e004/` 以下） | 内容 |
|---|---|
| `driver/` | 下の表のファイル |
| `mono-scene-fm-src/` | #4891 の commit `47e42258354aca6c0559de8258aa56f9caafeae7` の `src`（`git archive`、変更なし） |
| `vjepa2-official/` | 公式コードの commit `204698b45b3712590f06245fbfba32d3be539812` |
| `weights/` | ViT-L の重み |
| `reference/` | 公式コードの出力（8フレーム）と、E005 の V-JEPA の結果の写し |
| `features/m001-vjepa21-l-w64-v1/`、`features/m001-vjepa21-l-w32-v1/` | 抽出した特徴（各32例、22.8 GB） |
| `trial/<job>/`、`runs/<job>.json` | 試走の特徴、抽出ジョブの要約 |
| `read/` | 読み取り試験の結果（条件ごとと比較） |

| `driver/` のファイル | 役割 | SHA-256 |
|---|---|---|
| `conditions.py` | 固定条件、版の照合、ViT-L の読み込み | `c3c7b8946e5684af801596e747444fb3badb66564a8299db65cbdce66c6d838d` |
| `extract.py` | GPU での抽出。#4891 の `features/run.py` の `extract` をそのまま呼ぶ | `94fb1c0653f4d763b1f1dc9febe07759cea15426aa523c472facb41abfd14426` |
| `read_test.py` | CPU での読み取り試験と比較 | `16e63c0c7be43152502cd9ab718b16c00ed35958e5773ff38bc7a21a09b5a9f7` |
| `check_official.py` | 公式コードとの出力の比較（CPU） | `855e286c2dfdd212f2308007f182999413d8218fd9b1c6bcd71ddb66166fec9f` |
| `test_e004.py` | 上記の検査 | `80e52be3c66a3ee99f017fd09445c2fe0a9e7873246e017a42ce02521d212e3f` |
| `prepare.sh` | ソース・公式コード・重みの取得 | `f2bef6e1f3e1cb501f67a84c04225d2ed600e94e81dd574f80cefd3f0620f2c0` |

重みは `https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt`（5,151,198,524 bytes）。SHA-256 は `7ea9b7cb4a75d10644a8a8d42cff9e177b10dca8f02173f0eaf2b0bed82838c6`（取得したファイルの値。公式の値は公開されていない）。8 MiB 分割の MD5 は、配布元の ETag `75aac8d267d11f285683714d390dc0ed-615` と一致した。

## 条件

#4891 の ViT-G と同じもの：入力 768×448、ImageNet の正規化、FP32 の重み、BF16 autocast、Flash attention の強制、BF16 での保存、公式モデルの構築引数、窓の分け方の関数、奇数の最後の1コマを画像の経路に通す処理、読み取り試験の計算。

| | ViT-G（E005 の特徴） | ViT-L（E004） |
|---|---|---|
| モデル | `vit_gigantic_xformers`、1664次元・48層・26ヘッド | `vit_large`、1024次元・24層・16ヘッド |
| 重みのキー | `target_encoder` | `ema_encoder`（公式の hub が ViT-L に使うキー） |
| 窓 | 64フレーム、32ずつずらす | 64フレーム・32ずつ、または32フレーム・16ずつ |
| 抽出の GPU | A100 80GB、torch 2.15.0+cu132 | RTX 5060 Ti、torch 2.13.0+cu130（メモリの上限を 7 GiB に制限） |
| 映像の復号と縮小 | meiji-ia の環境（版の記録なし） | PyAV 18.1.0、OpenCV 5.0.0 |
| 読み取り試験の計算 | A100（保存済みの結果） | 3条件とも CPU。対照は保存済みの結果とも比べる |

- **2枚目**：教師だけを 30 fps で1コマ後ろにずらし、同じ特徴から読む。係数を2枚目で推定し直した値が主、1枚目の係数のままの値が参考。最後に余った1コマには2枚目がないので、その特徴は2枚目の試験から除く（今回の32例の採点時刻には1つも当たらない）。
- **区間**：全点をまとめた率について、4クリップを復元抽出する 256 通りをすべて計算した95%区間。クリップごとの値も出す。4クリップしかないため、区間の幅そのものも不確か。
- **判定**：元の格子、1枚目、ボール、特徴だけの 32 px 以内率（768×448 上）で行う。区間が −5ポイントをまたぐかどうかも別に出す。
- 版名・モデル・次元・窓・重みの SHA のどれかが条件と違う特徴は、読み取り試験が拒否する。

## コマンド

作業場所は `.claude/worktrees/issue-4894-vjepa-ball`。抽出は共有の training queue からだけ動く（`TENNIS_RUN_ID` がなければ止まる）。中断した抽出は、同じ条件の再投入で残りの例から続く。

```bash
D=outputs/ball_detection/vjepa-ball/e004/driver
bash $D/prepare.sh .                                              # 取得済みなら SHA の表示だけ
CUDA_VISIBLE_DEVICES= .venv/bin/python $D/check_official.py --data data
CUDA_VISIBLE_DEVICES= .venv/bin/python $D/read_test.py --data data points
(cd $D && DATA=$OLDPWD/data CUDA_VISIBLE_DEVICES= $OLDPWD/.venv/bin/python -m pytest \
  -c /dev/null --rootdir . -p no:cacheprovider -q test_e004.py)

# GPU（training queue）
.venv/bin/python -u $D/extract.py --data data trial               # 最長の1例を2条件で。特徴は別の場所に置く
.venv/bin/python -u $D/extract.py --data data l-w64
.venv/bin/python -u $D/extract.py --data data l-w32

# CPU（ローカルジョブ）
.venv/bin/python -u $D/read_test.py --data data measure g-w64     # 対照。E005 の値との比較も出す
.venv/bin/python -u $D/read_test.py --data data measure l-w64
.venv/bin/python -u $D/read_test.py --data data measure l-w32
.venv/bin/python -u $D/read_test.py --data data compare
```

## 抽出の前の確認

2026-12-23〜24 に CPU で確かめたこと。

- ViT-L の `ema_encoder` は 302 個の重みがすべて FP32 で、公式の構築方法と抽出側の構築方法の両方に、欠けも余りもなく読み込めた。
- `clip_000` の cam0 の8フレーム（768×448、FP32）と、その先頭の1コマ（画像の経路）で、抽出側の出力は公式コードの出力と、BF16 に丸めた後で全要素が一致した。CPU の BF16 autocast と FP32 の差は、コサイン類似度の平均が動画 0.9989・画像 0.9997、最小が動画 0.942・画像 0.988。
- 長さ 1〜199・423・1,056 フレームで、窓の分け方が 64・32 とも仕様どおりで、すべての時刻がちょうど1回ずつ埋まった。
- 教師から作った点の `points_sha256` は E005 の `ac14ff2ae3e880fdb65ea1e64ca6206ae8a26cfac22f97188cec46ac42552759` と一致した。

| val のボールの点 | clip_002 | clip_023 | clip_032 | clip_047 | 計 |
|---|---:|---:|---:|---:|---:|
| 1枚目 | 163 | 167 | 56 | 56 | 442 |
| 2枚目 | 167 | 167 | 56 | 56 | 446 |

- 取得済みだった ViT-G の8例（`clip_000`・`clip_002`）は、特徴の版とメタデータの SHA が E005 の記録と一致した。この8例で、クリップごとに分けられるように書いた読み取り試験が、#4891 の `probe` と同じ値を返した。

## 結果

抽出と読み取り試験は 2026-12-24 に終わった。job、出力の SHA-256、結果と解釈は[実験記録 E004](../experiments/E004.md) が正本。
