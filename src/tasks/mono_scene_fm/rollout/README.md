# 何ステップか続けて自分を直す FM（新しい E、E038）

設計の正本は [#5081](https://github.com/Motoki0705/tennis-lab/issues/5081) の §3。値は [configs/e038.json](../configs/e038.json) で、
その `undecided` に、まだ決まっていない値の名前が並ぶ。**1 つでも残る間は、学習は始まらない**（`Config.require_decided`）。
試験と計時は、そこにある仮の値で動く。

学習の進め方・データ・checkpoint・再開は [selfcorrect](../selfcorrect/README.md) と同じ物を使う
（`config.Common`・`network.Tokens`・`updater.BaseUpdater`・`run.BaseLearner` が共通の親）。ここには、違う物だけがある。

| ファイル | 役割 |
|---|---|
| [config.py](config.py) | 値の型。描画の見た目（`marks.LOOK`）も、設定として記録に残す |
| [schedule.py](schedule.py) | 組の種類（初回・基本・Rollout）と、更新の番号で決まる割合 |
| [rope.py](rope.py) | 映像の格子への注意。頭の半分は、前の推定の点を中心に見る（Partial 2D RoPE） |
| [geometry.py](geometry.py) | 前の推定の点。位置・深度・変位と、2 つの対数分散 |
| [network.py](network.py) | FM 本体と、接触・信頼度・足の状態のヘッド |
| [uncertainty.py](uncertainty.py) | 投影した点の、対数分散つきの損失 |
| [feet.py](feet.py)・[foot_teacher.py](foot_teacher.py) | 足の裏の点と、足の状態の教師（`allmatch-feet-v1`） |
| [motion.py](motion.py) | 人物の動き・接地・手の届く距離の損失 |
| [tables.py](tables.py) | 接触の表と足の表。視点ごとに引く |
| [terms.py](terms.py) | 1 回の予測の、全部の損失。重みを掛ける前と後の値と、教師の件数 |
| [objective.py](objective.py) | 1 更新の予測の順と、その間の受け渡し |
| [updater.py](updater.py)・[run.py](run.py) | 学習率と記録。[selfcorrect/run.py](../selfcorrect/run.py) に渡す `Learner` |
| [sampler.py](sampler.py) | 16 ステップの生成 |
| [gradients.py](gradients.py) | 各損失が共有の層を引く強さ。損失の重みを決める材料 |
| [timing.py](timing.py) | 1 更新の時間と最大メモリ。特徴と描画は乱数で、読み込みは含まない |
| [local.py](local.py) | 手元の 16 GB の GPU で、本物の描画と再符号化を使い、全部の種類を 1 度ずつ |

## 1 更新

4 組の予測を、3 回までの呼び出しにまとめる。

| 呼び出し | 中身 | 勾配 |
|---|---|---|
| `quiet` | 履歴ありの基本の 1 ステップ前と、Rollout の先頭。映像だけを見る | なし |
| `main` | 全部の組の、損失のある予測 | あり |
| `last` | Rollout の 2 つ目。`main` の予測で Euler を 1 歩進めた状態から | あり |

- 呼び出しの間では、状態にも、前の推定から読む値にも勾配を通さない。読んだ値を使う側は学ぶ。
- Rollout の 1 つ目の状態は、組のノイズと、先頭が見た行き先を混ぜて作る。速度の教師は、その状態から本当の行き先へ向かう速度（補正速度）。
- **変位の基準点。** 学習の Rollout では、描いても描かなくても先頭が基準点になる（`t+1` で変位 0・有効）。推論では、描いたか `starts` に入れた
  ステップだけが基準点になり、どちらも無い生成では変位はずっと無効（基本 FM の履歴ありと同じ入力）。Visual なしの推論で、どちらの形を使うかは後で決める事として残す。
- dropout の乱数は、更新の番号と呼び出しの名前から作る。組の種類が変わっても、ほかの更新の乱数は動かない。

## 記録の読み方

- 損失は `役割/名前`。役割は `first`・`basic`・`basic_with_history`・`rollout_1`・`rollout_2`（描いた組は `_drawn` が付く）。その役割の組が無い更新には、行も無い。
- `名前` は重みを掛ける前、`weighted_名前` は掛けた後、`名前_targets` は教師の件数。**件数が 0 なら値も 0 で、誤差が 0 という意味ではない。**
- **足の状態のヘッドの「滑走」は使えない。** 教師の滑走は信用できる判定にならず、全部を判定不能にした。学習に正解が 1 件も無い。
- `calls` は、順伝播と逆伝播の、状態の数と呼び出しの数（`forward_states`・`forward_passes`・`backward_states`・`backward_passes`）。
- `lowest_fraction_*`・`highest_fraction_*` は、対数分散が下限・上限から範囲の幅の 5% 以内にある点の割合。
- 対数分散の損失は、有効な点の全部で 1 つの平均を取る。点の数は関節が球の 88 倍（4 人の時）なので、球の重みは小さい。球と関節の値は別々に出る。

## 学習の前に測る物

```bash
# 各損失が共有の層を引く強さ。学習した重みが要る（始めの重みでは 0 になる）
python -m src.tasks.mono_scene_fm.rollout.gradients --root ROOT --events EVENTS --feet FEET \
    --cache CACHE --checkpoint CHECKPOINT --output OUT
# 1 更新の時間とメモリ
python -m src.tasks.mono_scene_fm.rollout.timing --allmatch ROOT --events EVENTS --feet FEET \
    --checkpoints ckpt --output OUT
```

どちらも `--cpu` を付けると、小さなネットワークで始めから終わりまで通す。数値には意味がない。
