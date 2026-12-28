# 自分の予測を映像と見比べて直す FM（E035）

設計の正本は[本人のコメント](https://github.com/Motoki0705/tennis-lab/issues/4891#issuecomment-8155312120)、
決めたことと評価の読み方は [E035 の登録](../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md)、
値は [configs/e035.json](../configs/e035.json)。

| ファイル | 役割 |
|---|---|
| [config.py](config.py) | 全部の値。既定値はない |
| [network.py](network.py) | FM 本体。1 度読んだ映像の Key・Value を、全部の予測が共有する |
| [geometry.py](geometry.py) | 予測の投影、変位、`s` による量子化 |
| [schedule.py](schedule.py) | 時刻・戻し方・層を抜く抽選と、推論で描画する歩 |
| [order.py](order.py) | 各更新の視点・反転・抽選と、元の映像が要る更新の先読み |
| [objective.py](objective.py) | 同じ状態からの 2 回の予測と損失。描き直しの境界 `Redraw` |
| [optimizer.py](optimizer.py) | Muon ＋ AdamW と、3 つの EMA |
| [updater.py](updater.py) | 1 視点・4 組からの 1 更新 |
| [sampler.py](sampler.py) | 1 本の生成。歩数と描画の頻度は引数 |
| [data.py](data.py) | 640 視点とその反転、特徴の 2 つの版 |
| [supply.py](supply.py) | 更新の順に、特徴と、要る時だけ元の映像を GPU へ出す |
| [run.py](run.py) | 学習・checkpoint・再開。val の損失は記録だけ |
| [job.py](job.py) | 学習と評価のジョブ。学習の前に、使い捨てのモデルで時間・メモリ・再開を確かめる |
| [score.py](score.py) | 評価の生成。視点を 1 度読み、9 通りの歩数と描画の頻度で生成する |
| [tables.py](tables.py) | 保存した予測の採点。CPU だけ |
| [timing.py](timing.py) | 1 更新の部分ごとの時間と最大メモリ、`torch.compile` の有無 |

描画と再エンコードは [redraw](../redraw/README.md)。データ・統計・損失の部品・教師は、これまでの
[training](../training) と [allmatch](../allmatch) を使う。

## 形

N は組、F は時刻、P はいる選手（2 か 4 人）。

| 値 | 形 |
|---|---|
| 状態・速度 | 球 `[N,F,3]`、選手 `[N,F,P,135]`、静的 `[N,P,11]` |
| 映像の特徴 | `[ceil(F/2),28,48,768]`。2 時刻のトークンが、同じ 1 枚の格子を見る |
| 戻す点 | `[N,F,1+22P,7]`。先頭が球で、続いて選手ごとの 22 関節。`(u, v, 深度, Δu, Δv, 位置の有効, 変位の有効)` |

空の枠のトークンは作らない。

## 守っていること

- **勾配を切るのは、1 回目の予測を 2 回目へ渡す所だけ。** 描画と、履歴用の予測（最後に描いた時の代わり）は勾配なし。
- **描画のない更新では、描画を読む重みの勾配は `None`。** 0 を渡すと Muon が運動量だけで動かす。
- **カメラの値は投影と損失にだけ使う。** ネットワークには渡さない。
- **長い視点（800 時刻から）は、逆伝播の時に途中の値を計算し直す。** メモリと時間だけが変わり、重みはビット単位で同じ。
- **抽選は設定の seed と更新の番号だけで決まる。** 再開しても同じで、描画の要る更新が先に分かる。

## ジョブ

```bash
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e035 train            # 続きは train RUN_ID
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e035 evaluate RUN_ID
```

`plan` は投入するコマンドを表示するだけで、`submit` で投入する。検査に落ちたジョブは `failed.json` と
`check.json` に理由を残して終わる。採点は評価の出力を手元に取ってから行う。

```bash
python -m src.tasks.mono_scene_fm.selfcorrect.tables --run DIR --root VERSIONS --frames FRAMES \
    --contacts CONTACTS.json --output OUT
```

## 計時

```bash
python -m src.tasks.mono_scene_fm.selfcorrect.timing \
    --allmatch /hpc_share/$USER/data/mono_scene_fm/allmatch-v1 --checkpoints /hpc_share/$USER/ckpt --output DIR
```

`DIR/network.json` を、1 つ測るごとに書き直す。`plain.mean` は、測った 60 更新を長さと組の種類で
あてはめて求めた、学習全体での平均。`largest_worst` は最も大きい視点で 4 組とも描画を使う時で、
入らなければ `too_large` に理由が残る。
`--compile` を付けると `compiled` も測る。同じ 60 更新を 2 周する。2 周目の `updates_with_new_graphs` が 0 でなければ、長さが変わるたびに作り直している。
