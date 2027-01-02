# 何ステップか続けて自分を直す FM（新しい E、E038）

設計の正本は [#5081](https://github.com/Motoki0705/tennis-lab/issues/5081) の §3。値は [configs/e038.json](../configs/e038.json) で、
その `undecided` に、まだ決まっていない値の名前が並ぶ。**1 つでも残る間は、本学習は始まらない**（`Config.require_decided`）。
試験・計時・係数を測るための短い学習は、そこにある仮の値で動く。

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
| [sampler.py](sampler.py) | 16 ステップの生成。描くステップと、変位の決まりを受け取る |
| [conditions.py](conditions.py) | 比べる生成の一覧と、同じ入力のステップを 1 回で済ませる木 |
| [evaluate.py](evaluate.py)・[generations.py](generations.py) | 生成（GPU）と採点（CPU）のジョブ。視点ごとに保存し、途中から続ける |
| [readings.py](readings.py) | 保存した生成から読む値。位置・動き・接触・信頼度・足・打球時の距離 |
| [choice.py](choice.py) | 描くステップを選ぶ規則（[E038.md](../../../../knowledge/research/4891-qwen4-fm/experiments/E038.md) に先に登録した物） |
| [results.py](results.py)・[report.py](report.py) | 選ぶための表（段 A）と、主評価の表（段 B） |
| [job.py](job.py)・[study.py](study.py) | サーバーのジョブの入口と、[selfcorrect/job.py](../selfcorrect/job.py) に渡す `Study` |
| [timing.py](timing.py) | 1 更新と 1 生成の時間と最大メモリ。特徴は乱数で、読み込みは含まない |
| [gradients.py](gradients.py)・[weights.py](weights.py) | 各損失が共有の層を引く強さと、そこから損失の係数を決める規則 |
| [calibration.py](calibration.py) | 予測した分散が、実際の誤差と合っているか。球と関節を分ける |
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
- **変位の基準点。** 学習の Rollout では、描いても描かなくても先頭が基準点になる（`t+1` で変位 0・有効）。推論の決まりは 2 つあり、
  `sample(rule=…)` で必ず選ぶ（既定値は無い）。どちらを使うかは E038.md の「変位の基準」に書く。
  - `step-before`: 1 つ前の推定からの変位。描いた直後と、`starts` に入れたステップの直後と、2 ステップ目は 0。いつも有効で、学習と同じ形になる。
  - `last-start`: 最後に描いたか `starts` に入れたステップからの変位。まだ無ければ無効。
- dropout の乱数は、更新の番号と呼び出しの名前から作る。組の種類が変わっても、ほかの更新の乱数は動かない。

## 記録の読み方

- 損失は `役割/名前`。役割は `first`・`basic`・`basic_with_history`・`rollout_1`・`rollout_2`（描いた組は `_drawn` が付く）。その役割の組が無い更新には、行も無い。
- `名前` は重みを掛ける前、`weighted_名前` は掛けた後、`名前_targets` は教師の件数。**件数が 0 なら値も 0 で、誤差が 0 という意味ではない。**
- **足の状態のヘッドの「滑走」は使えない。** 教師の滑走は信用できる判定にならず、全部を判定不能にした。学習に正解が 1 件も無い。
- `calls` は、順伝播と逆伝播の、状態の数と呼び出しの数（`forward_states`・`forward_passes`・`backward_states`・`backward_passes`）。
- `lowest_fraction_*`・`highest_fraction_*` は、対数分散が下限・上限から範囲の幅の 5% 以内にある点の割合。
- 対数分散の損失は、有効な点の全部で 1 つの平均を取る。点の数は関節が球の 88 倍（4 人の時）なので、球の重みは小さい。球と関節の値は別々に出る。

## サーバーのジョブ

`submit.sh submit e038 段`（[scripts/meiji](../scripts/meiji/submit.sh)）で出す。決め方と結果は
[E038.md](../../../../knowledge/research/4891-qwen4-fm/experiments/E038.md) に書く。

| 段 | 中身 | 残る物 |
|---|---|---|
| `check` | 計時と、少ない視点での学習・再開の確認 | `timing/`・`check.json`。重みは消す |
| `pilot [--resume RUN]` | 本学習の序盤だけの短い学習（[e038-pilot.json](../configs/e038-pilot.json)）と、続けて `gradients` | checkpoint と記録。2,500 更新ごとの重みを `kept/` に |
| `gradients RUN` | `pilot` の重みで、勾配の比・係数・分散の当たり具合を測る | `gradients/gradients.json` と、例ごとの行 |
| `train [--resume RUN]` | 本学習。`undecided` が残っていれば、何も読まずに止まる | checkpoint と記録。20,000・40,000・50,000 更新の重みを `kept/` に |

- **置き場。** checkpoint と記録は、Drive の `outputs/mono_scene_fm/train/e038-pilot-train/RUN/` と `e038-rollout-train/RUN/` へ送る。
  そこに残るのは新しい 2 つと最後だけ。節目の重みは、サーバーの実行フォルダ（`runs/RUN/kept/`）だけにあり、
  `meiji_ia.py fetch RUN kept/step-40000.ckpt --to DIR` で手元へ写す。
- **再開。** 同じ commit の checkout から `submit.sh submit e038 train --resume RUN`。commit・設定・データのどれかが違えば止まる。
  節目の重みも、前の実行フォルダから引き継ぐ。
- **`pilot` の重みは設定が違うので、本学習はそこから始められない。** 係数は、`gradients.json` を見てから次で写す。自動では入らない。

```bash
python -m src.tasks.mono_scene_fm.rollout.weights gradients.json           # 表を見るだけ
python -m src.tasks.mono_scene_fm.rollout.weights gradients.json --write   # e038.json に書き、undecided を空にする
```

## 評価

描くステップの集合 S を 001 の検証用で選び（段 A）、選んだ S で 001 と 006 を評価する（段 B）。生成と採点は別のジョブで、どちらも
[e038_evaluate.sh](../scripts/meiji/e038_evaluate.sh) を `meiji_ia.py submit` に渡す。

| 順 | キュー | 引数 | 中身 |
|---|---|---|---|
| 1 | gpu | `generate steps RUN --training e038-rollout --rule RULE` | 37 条件。001 の 44 視点 |
| 2 | cpu | `score DIRECTORY --workers 8` | 採点と `tables/results.md`。S を選ぶ |
| 3 | gpu → cpu | `generate seeds RUN … --drawn S --second 次点` | 雑音の種 1・2。記録だけ |
| 4 | gpu → cpu | `generate report RUN … --drawn S` | S・描かない・変位だけ同じ対照。001 と 006 の 155 視点 |

- `DIRECTORY` は、生成のジョブの `summary.json` の `name`。commit・重み・条件・視点から作るので、**同じ commit で同じ引数を出し直すと、残りの視点から続く。**
- 生成は `/hpc_share/$USER/data/mono_scene_fm/e038-generations/` に残り、Drive へは送らない（段 A で約 15 GB）。Drive に残るのは採点と表だけ。
- `--trial` は、一番長い視点と短い視点だけで時間とメモリを測る。置き場は別になり、表では何も選ばない。
- 1 視点の秒は、その条件を 1 つだけ生成した時の値に直してある。実際のジョブは共有するので、もっと速い。
- 信頼度の比・利得は [calibration.py](calibration.py) と同じ定義。足の状態と接触は、件数を足してから割る。接触のしきい値は 001 で決め、001 の各クリップにはほかのクリップで決めた値を使う。
