# 自分の予測を映像と見比べて直す FM（E035・E036）

設計の正本は[本人のコメント](https://github.com/Motoki0705/tennis-lab/issues/4891#issuecomment-8155312120)、
決めたことと評価の読み方は [E035 の登録](../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md)、
値は [configs/e035.json](../configs/e035.json)。E035 と比べる条件（[E036](../../../../knowledge/research/4891-qwen4-fm/experiments/E036.md)）は[下](#比べる条件)。

| ファイル | 役割 |
|---|---|
| [config.py](config.py) | 全部の値。既定値はない。条件の設定ファイルは、もとの設定との差だけを持つ |
| [network.py](network.py) | FM 本体。1 度読んだ映像の Key・Value を、全部の予測が共有する |
| [geometry.py](geometry.py) | 予測の投影、変位、`s` による量子化 |
| [schedule.py](schedule.py) | 時刻・戻し方・層を抜く抽選と、推論で描画する歩 |
| [order.py](order.py) | 各更新の視点・反転・抽選と、元の映像が要る更新の先読み |
| [objective.py](objective.py) | 同じ状態からの 2 回の予測と損失。描き直しの境界 `Redraw` |
| [contacts.py](contacts.py) | 接触の表を 1 つの視点から見た形にし、損失の教師にする |
| [physics.py](physics.py) | 接触と、その間の飛行の損失 |
| [optimizer.py](optimizer.py) | Muon ＋ AdamW と、3 つの EMA |
| [updater.py](updater.py) | 1 視点・4 組からの 1 更新 |
| [sampler.py](sampler.py) | 1 本の生成。歩数と描画の頻度は引数 |
| [data.py](data.py) | 640 視点とその反転、特徴の 2 つの版 |
| [supply.py](supply.py) | 更新の順に、特徴と、要る時だけ元の映像を GPU へ出す |
| [run.py](run.py) | 学習・checkpoint・再開。条件を並べて学習することもできる。val の損失は記録だけ |
| [job.py](job.py) | 学習と評価のジョブ。学習の前に、使い捨てのモデルで時間・メモリ・再開を確かめる |
| [scope.py](scope.py) | ジョブの規模。本番の値と、[短い通し確認](#短い通し確認)の値 |
| [reading.py](reading.py) | 通し確認の最後の、読み出しの速さ |
| [score.py](score.py) | 評価の生成。視点を 1 度読み、9 通りの歩数と描画の頻度で生成する。別のジョブで、描き直しだけを外した生成（`GEOMETRY_ONLY`）、描き直しの直しが戻る原因を分ける生成（`CAUSES`）、その直しを保つ生成（`LASTING`）も行う |
| [some.py](some.py) | 毎ステップ描く生成の、ステップごとの誤差を測る 59 視点 |
| [estimates.py](estimates.py) | 各歩で見えていた行き先（全部の歩の推定）のファイル |
| [pictures.py](pictures.py) | 主の生成が描いた映像の動画。サーバーにだけ置く |
| [tables.py](tables.py) | 保存した予測の採点。CPU だけ |
| [summary.py](summary.py) | 採点の結果を、人が比べる表（`tables.md`）にする |
| [visual.py](visual.py) | 描き直しだけを外した生成と、主の生成の比較。CPU だけ |
| [movies.py](movies.py) | 採点が選んだ視点の動画。元の映像の上と、3D のコート。CPU だけ |
| [curves.py](curves.py) | 1 本の学習の途中の重みを、同じ視点・同じノイズで測る（生成の誤差、損失の内訳、`x̂₁` の誤差） |
| [errors.py](errors.py) | 多くの場面の誤差を GPU でまとめて出す。値は採点（CPU）と同じ |
| [curve_tables.py](curve_tables.py) | `curves.py` の値の集計と、登録した判定。CPU だけ |
| [curve_details.py](curve_details.py) | 同じ値の内訳（重みを掛けた成分、学習に使った視点との差、隣どうしの重みの差、`s` ごと）。判定はしない。CPU だけ |
| [cause_tables.py](cause_tables.py) | `CAUSES` の生成の集計と、登録した判定。CPU だけ |
| [lasting_tables.py](lasting_tables.py) | `LASTING` の生成の集計と、登録した選び方・採用の線。CPU だけ |
| [local.py](local.py) | `LASTING` を、手元の 16 GB の GPU で、001 の val の 9 視点だけ。先に見るための値で、選ぶのには使わない |
| [gradients.py](gradients.py) | 接触と飛行の各損失が、共有の重みをどれだけ強く引くかの表 |
| [start.py](start.py) | 無学習のネットワークでの、接触と飛行の各損失。CPU だけ |
| [weights.py](weights.py) | 上の 2 つの結果から、損失の重みを決める規則 |
| [beginning.py](beginning.py) | A・B・D・E の学習の始めを、C の同じ更新と比べる |
| [timing.py](timing.py) | 1 更新の部分ごとの時間と最大メモリ、`torch.compile` の有無 |

新しい E（[rollout](../rollout/README.md)）も、ここの設定・ネットワーク・更新・学習の共通の親（`config.Common`・`network.Tokens`・`updater.BaseUpdater`・`run.BaseLearner`）を使う。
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

## 比べる条件

設計の正本は[本人のコメント](https://github.com/Motoki0705/tennis-lab/issues/4891#issuecomment-8171252556)。C は E035 そのもの。

| 条件 | 設定 | C との差 |
|---|---|---|
| A | [e036-a.json](../configs/e036-a.json) | 描画も再エンコードもしない。描画に当たった組も、投影で直す。変位は、描画する条件と同じ歩から数える |
| B | [e036-b.json](../configs/e036-b.json) | 描いた映像の特徴の隣に、差の代わりに同じ大きさの 0 を置く |
| D | [e036-d.json](../configs/e036-d.json) | 接触の種類・接触までの時間・打った人を当てるヘッドと、その損失、手が届く距離の損失を足す |
| E | [e036-e.json](../configs/e036-e.json) | D に、接触の間の速度・運動方程式・バウンド・接触の前後のつながり・床の損失を足す |

どの条件も、次は C と同じになる（[test_conditions.py](../../../../tests/unit/tasks/mono_scene_fm/selfcorrect/test_conditions.py)）。

- **始めの重み。** 使わない層も残す。同じ順に作るので、共通の重みは C とビット単位で同じ。D・E のヘッドは最後に、別の乱数から作る。使わない層の勾配は `None` か 0 なので、
  勾配ノルムの上限にも、ほかの重みの更新にも効かない。
- **視点の順・反転・時刻・組の種類・抜く層。** 抽選の種は設定の名前ではなく `draws_of` から作り、全条件が `e035-selfcorrect` を指す。
- **雑音と dropout。** A は、描画を読むはずの層で、同じ大きさの dropout を引いて捨てる。引かないと、最初の描画から後の dropout が
  全部ずれる。checkpoint の `rng` と `dropout_rng` は、同じ更新数ならどの条件でも同じになる。
- **記録。** `Config.record()` は、E035 と同じ項目を書かない。E035 の checkpoint と記録は、そのまま読める。

バイアス・埋め込み・gain には weight decay をかけない（[optimizer.py](optimizer.py)）。これは本人のコメントに書かれていない、E035 からの決まり。

### 接触と飛行の損失（D・E）

接触は、クリップごとに 1 つの表（`allmatch-events-v1`）から読む。ジョブは特徴を読む前に `VERSIONS/events.json` の SHA-256 を設定の
`table_sha256` と比べ、学習と検証の全視点で教師を作れることを確かめて、件数の合計をログに書く（`Contacts of train`・`val`）。
**設定の `decided` が `false` の間は、決まっていない値があり、学習は始まらない。** 決めた値と規則は [E036 の登録](../../../../knowledge/research/4891-qwen4-fm/experiments/E036.md#決めた値)。

- **表の時刻は cam0 の元のコマ（59.94 Hz）。** 視点の時刻も `cam0_frame` から秒にし、間隔が一定でない差分を使う。
  `side`・`hitter` は cam0 から見た枠で、反対側のカメラと左右反転の読み替えは `contacts.as_seen` だけが行う。
- **`known` の外は「不明」。** 接触なしの例にも、飛行にも使わない。不明な接触が近いかもしれない時刻は、接触までの時間の教師からも外す。
- **打った人は 3 通り。** 個人が分かれば 1 人、側だけなら 2 人のどちらでもよい、不明なら損失なし。
- **速度の損失だけが、教師の球の差分と比べる。** だから、測れずに補った球（視点ごとの `ball_estimated`）と、教師の球が乱れている時刻（`disorder`）を、
  差分の端のどちらかに含めば除く。ほかの損失は予測した球だけを使うので、その時刻も使う。除いた数と含んだ数は `targets` の
  `moves_left_out_*`・`bends_with_*`・`fits_with_*`。補った球の印がない表と、コマの時刻が教師と違う表では止まる。
- **接触の時刻の球は、その前後の飛行から別々に求める。** 予測した球の前後 `side_window` 秒に、重力と空気抵抗を入れた曲線を当てはめる。
  接触をまたぐ差分は使わない。片側しか見えない打点は、手の届く距離だけに重み `one_side` で使う。
- **両手か不明の打点は、外れの小さい方の手で数える。** 距離は手首と球の間で、許容帯 `reach` の中なら損失は 0。
- **各損失は、有効な重みの和で割った平均。** 該当がなければ 0 で、勾配もない。手の距離と飛行の損失には、さらに FM の時刻 `s` を掛ける。

1 回目と 2 回目の両方の予測に足す。更新の行には、各損失（`dynamics` など）と、重みを掛けた値（`weighted_dynamics`）、その更新の教師の件数
（`targets`）が残る。`reach_m` は手首と球の距離で、`targets.reaches` が 0 の行では意味がない。
生成では、最後の歩で言ったことを `events/視点.npz`（`logits`・`until`・`hitter`）に残すだけで、3D には戻さない。

重みは、E035 の途中の checkpoint から測った損失ごとの勾配の大きさと、無学習での損失から決める。

```bash
python -m src.tasks.mono_scene_fm.selfcorrect.gradients --root ROOT --list   # 要る映像
python -m src.tasks.mono_scene_fm.selfcorrect.gradients --root ROOT --videos VIDEOS --events events.json \
    --checkpoint resume-N.ckpt --encoder ENCODERS --cache FEATURES --output gradients.json
# 同じ測定を 5,000 更新の checkpoint で。ほかに --reference 5000 を足す
python -m src.tasks.mono_scene_fm.selfcorrect.start --root ROOT --events events.json \
    --checkpoint resume-N.ckpt --output start.json                            # CPU、統計だけを読む
python -m src.tasks.mono_scene_fm.selfcorrect.weights --measured gradients.json --start start.json \
    --early reference-5000.json --output weights.json
```

`gradients` は、規則が決めた更新数（25,000）の checkpoint だけを受け付ける。`--reference N` を付けた時だけ N 更新のものを測り、
結果に `reference: true` と書いて、重みは出さない。`weights` は、3 つの結果の設定・接触の表・視点・時刻がそろわなければ止まる。
床の重みだけが、無学習での損失と 5,000 更新での比にもよる。

`ratio` は、同じ視点・同じ時刻での、E035 の全損失の勾配ノルムに対する比の中央値。括弧の中は `s` を掛けた後。設定の重みは掛けていない。
`gradients.json` の `weights` は、[登録した規則](../../../../knowledge/research/4891-qwen4-fm/experiments/E036.md#λ-の規則)で決まる重み。
`reach_by_ball` と `reach_by_player` は、手の届く距離の損失が球の出力だけ、選手の出力（位置・姿勢・体型）だけを通って共有の重みに作る勾配で、重みの計算には使わない。
`--events` の SHA-256 が設定の `table_sha256` と違えば止まる。設定が空の時は、そう書いて続ける。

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
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e035 geometry RUN_ID EVALUATION                  # EVALUATION は evaluate の run
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e035 halfway RUN_ID UPDATES SHA256 --after RUN_ID  # 途中の重み
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e035 curves RUN_ID --after RUN_ID  # 5,000 更新ごとの重み 10 個
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e035 causes RUN_ID --after RUN_ID  # 描き直しの直しが戻る原因
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e035 lasting RUN_ID --after RUN_ID  # 描き直しの直しを保つ
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e035 smoke            # 短い通し確認
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e036-b train 256G [--resume RUN_ID] [--after RUN_ID]
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e036-b evaluate RUN_ID main|all [--after RUN_ID]
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e036-d evaluate RUN_ID chosen GENERATION [--after RUN_ID]  # D・E だけ
```

A・D・E も B と同じ書き方。`main` は 16 歩・4 歩ごとの描画だけ、`all` は 9 通り。A は描画しないので `main` だけ。`chosen` は [C で選んだ生成](#選んだ生成を-de-にも当てる)の 1 通りだけ。`--after` は、その run が成功で終わってから始める。
`256G` は、特徴を置く時に予約するメモリ。多いほど、更新のたびにディスクから読む特徴が減る。ほかの結果は変わらない。
特徴は開始から数分でメモリを取り終えるので、予約は 90 分後に 40 GiB へ減り、ほかの人のジョブが始められるようになる。
間に合わない時と、読む間に空きが足りなくなった時は、ジョブを止める。

`plan` は投入するコマンドを表示するだけで、`submit` で投入する。検査に落ちたジョブは `failed.json` と
`check.json` に理由を残して終わる。採点は評価の出力を手元に取ってから[行う](#採点と動画)。

`train` は特徴をまとめて読む前に、再開かどうかによらず、描画の経路で作った無加工の映像の特徴を保存した特徴と比べる
（[stored.py](stored.py)）。その前に、checkpoint を置く空きを確かめ、足りなければ止める。検査の再開と学習は、1 条件あたり最大 4 つ（10 GB）を同時に置く。視点ごとの差は `check.json` の `stored_features` に残る。視点の選び方と許容差、再開の決まりは
[E035 の登録](../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md#学習の前の検査)にある。

途中の保存は、重みなどの写しを RAM に取る間だけ学習を止め、書き込み・SHA-256・Drive への送信は更新と並行して行う
（[saving.py](../training/saving.py) の `Saver`）。前の保存が終わっていなければ、終わるまで待つ。最後の保存は、送り終わるまで待つ。
終わった保存は、その後の最初の更新の行の `checkpoint` に、止めた秒数とかかった秒数が残る。サーバーに書けなければ学習は止まり、
Drive に送れなければ `checkpoint_not_sent` と `summary.json` の `result.checkpoints_not_sent` に理由が残る。

**途中の保存に後の更新の値が混ざらないことは、学習の前の検査が本番の GPU で確かめる**（[snapshot.py](../training/snapshot.py)）。
再開の検査で流す短い学習のうち、途中で保存する 3 つを使う。GPU を止めて取った値と、`Saver` の写し（取った直後）、3 更新以上
進めてから書いたファイルを、重み・最適化・EMA・乱数の全項目でビット比較し、1 つでも違えば学習を始めない。`check.json` の `recovery.checkpoints` に、比べた項目の数
（`items`）、書くまでに進んだ更新の数（`updates_before_the_write`）、その間に変わったテンソルの数（`tensors_changed_by_them`）、
違った項目の名前（`different`）が残る。更新が進まなかった時と、どのテンソルも変わらなかった時は、確かめていないので合格にしない。
手元の GPU では、任意の commit の保存を[同じように比べられる](../../../../tests/benchmarks/README.md#途中の保存の写し)。

### 2 つの条件を 1 つのジョブで学習する

`e036-ae` は、E と A を並べて学習する（[config.py](config.py) の `TOGETHER`）。A だけの学習は、計算より特徴の読み込みで時間が決まる。並べれば、
1 度の読み込みを 2 つのモデルが順に使う。A だけ・E だけの投入も、今までどおりできる。

```bash
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e036-ae train 256G [--resume RUN_ID] [--after RUN_ID]
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e036-a evaluate RUN_ID main --trained-in e036-ae
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e036-e evaluate RUN_ID main|all --trained-in e036-ae
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh plan e036-e train 256G --resume RUN_ID --trained-in e036-ae  # A が壊れた時
```

- **値は、別々に学習した時とビット単位で同じ**（CPU で確認。GPU の計算は、1 つだけの学習でもビット単位では再現しない）。重み・最適化・EMA・雑音の乱数は
  モデルごとにある。dropout はプロセスに 1 つの乱数を使うので、順番が来るたびに、そのモデルの続きの状態へ入れ替える（`run.Learner.turn`）。
- **並べられるのは、比べる項目（描画・差・接触・飛行）だけが違う設定。** ほかが 1 つでも違えば始まらない。
- **出力は条件ごとのディレクトリ**（`e036-e/`・`e036-a/`）で、中は 1 つだけ学習した時と同じ形。`config.json` と `summary.json` の `beside` が、一緒に学習した条件。
  `check.json`・`failed.json` は 1 つで、検査の時間は 2 つの合計、メモリは 2 つとも載せた時の最大、再開の結果は条件ごと。
- 更新の行の `seconds` は、そのモデルの更新と、読み込みの待ち。待ちは共通なので、2 つを足す時は 1 回だけ数える。
- **`e036-ae` の続きは 2 つとも、同じ更新から。** 保存は、2 つのファイルが揃ってから目録を書き換える。更新数の違う組は断る。
- **片方が壊れたら、もう片方だけを続ける。** `e036-e`（または `e036-a`）の `train` に、元の run と `--trained-in e036-ae` を渡す。そこからは 1 つだけの学習で、出力も
  その形になる。次に続ける時は、その run を `--resume` に渡すだけでよい。値は、始めから 1 つだけで学習した時とビット単位で同じ（CPU で確認）。

### 短い通し確認

`smoke` は、学習のジョブと評価のジョブと同じ関数を、少ない例で続けて呼ぶ。本番が最初に約 230 GB を読む前に、GPU での誤りを見つけるためのもの。設定を選ぶためには使わず、重みは最後に消す。

本番と違うのは次だけ。値の違いは [scope.py](scope.py) に、学習の後の流れは `job.trial` にある。読み出しの計測と評価は別々のプロセスで、片方が落ちてももう片方を行い、結果を残してからジョブを失敗で終える。重みはどちらの場合も消す。

| | 本番 | 通し確認 |
|---|---|---|
| 学習の視点 | 640 とその反転 | 14 とその反転。4 人と 2 人の最長、計算し直さない中の最大、最短と、残りを長さで均等に。別々のクリップ |
| 途中の検証／評価の視点 | 44／44 と 111 | 最短と最長の 2／001 の 1 と 006 の 2 |
| 保存した特徴と比べる視点 | 最短と、301 時刻に最も近い 2 つ | 4 人と 2 人の最長も足して 4 つ |
| 更新・warmup・保存と検証の間隔 | 50,000・1,000・5,000 | 80・8・40 |
| 検査で時間を測る更新 | 288 | 80（全更新） |
| 歩数と描画の頻度 | 9 通り | 16 歩・4 歩ごとと、8 歩・中間 1 回 |
| ジョブのメモリ、特徴と先読みに使う分、制限時間 | 256 GB、本番の割り当て、48 時間（評価は 96 GB・10 時間） | 64 GB、34 GB、90 分 |
| 特徴の置き場所 | 340 例が RAM、940 例が `/hpc_share` | 12 例と 16 例 |
| checkpoint | Drive にも送る | Drive に送らない。評価の後に消す |
| 評価 | 別のジョブ | 同じジョブの最後。出力は `evaluation/` |
| 読み出しだけの計測 | なし | 学習の後、評価の前に約 36 GB。[reading.py](reading.py) が、本番の順番・先読みの数・`supply` で読み、1 本ずつ読む時と 2 回ずつ交互に比べる。通し確認で読んだファイルは使わない |
| 記録 | `smoke` は偽 | `smoke` は真。この重みは、本番の続きにも評価にも使えない |

通し確認が通らない所: checkpoint の Drive への送信と、Drive からの取得。別のジョブでの再開（`train RUN_ID`。同じ読み込みは検査の再開が通る）。歩数と描画の頻度の残り 8 通り。CPU での採点は、出力を手元に取って `tables --smoke` で通す。

### 学習の始めを見る

1,000 更新と 3,000 更新を過ぎたら、C（E035）のログと比べる。サーバーのログの先頭 3,000 行を読むだけで、計算は手元の CPU。

```bash
bash src/tasks/mono_scene_fm/scripts/meiji/beginning.sh OUTPUT START.json C_RUN_ID e036-d=RUN_ID [e036-b=RUN_ID]
bash src/tasks/mono_scene_fm/scripts/meiji/beginning.sh OUTPUT - C_RUN_ID e036-a=RUN_ID                # A・B は START.json が要らない
```

`START.json` は [start.py](start.py) の出力。判定するのは先頭の 1 つで、後ろに並べた学習は、C との比を記録として出すだけ。
見る値と止める条件は [E036 の登録](../../../../knowledge/research/4891-qwen4-fm/experiments/E036.md#学習の始めに見ること)。**当たっても自動では止まらない。**
`e036-ae` の学習は、`e036-e=RUN_ID` と `e036-a=RUN_ID` に分けて見る。

## 採点と動画

評価のジョブの出力（`result-files`）を手元に取り、CPU で行う。155 視点・9 通りと E005・E029 で約 4 分、1.3 GB。

```bash
python -m src.tasks.mono_scene_fm.selfcorrect.tables --run DIR/result-files --root VERSIONS --frames FRAMES \
    --contacts CONTACTS.json --output OUT \
    --reference E005 E029 --data data --skeletons m001-skeleton-v2 --balls m001-ball-a1024dp-v1 --weights nets.pt
python -m src.tasks.mono_scene_fm.selfcorrect.movies --tables OUT --list > media.txt
rsync -a --bwlimit=2000 --files-from=media.txt meiji-ia:VERSIONS_ON_THE_SERVER/videos/ VIDEOS/
python -m src.tasks.mono_scene_fm.selfcorrect.movies --tables OUT --run DIR/result-files --root VERSIONS \
    --frames FRAMES --videos VIDEOS --output MOVIES
```

- `VERSIONS` には `inputs/` と `teacher/` が要る（`inputs/` が別の場所なら `--inputs`）。`FRAMES` は、映像の版の `manifest.json` と `version.json` だけでよい。
- 条件は `DIR` の `summary.json` から決まり、設定はその条件と同じでなければならない。E035 と E036 のどの条件にも使える。
  E036 の条件は、主の 1 通りだけの評価（`main`）でもよい。E035 には 9 通りが要る。
- `--reference` の行を外すと、その条件だけを採点する。E005・E029 は 001 の val の表だけに並ぶ。
- `tables` は、設定・版・重み・生成した全部の視点が 1 つでも違えば止まる。`OUT` には、読むための `tables.md`、全部の値の `tables.json`、視点ごとの `views.json` ができる。`tables.md` にない値の場所は、その「ほかの値の場所」に書いてある。
- 評価のジョブも GPU で同じ予測を採点している。`tables` は 6 つの指標を 2 つの試合・生成した全部の歩数と頻度で比べ、相対で 1e-5 を超えて違えば何も書かずに止まる。結果は `tables.json` の `job`。
- カメラの後ろに出た予測の点は、画像の上に位置がないので px と震えに入らない。数と割合を表の下に書き、1 つでもあれば、px が実際より良く見えると注を付ける。
- `OUT` や `MOVIES` が既にある時は、同じ予測・教師・採点のコードで作ったものなら、そのまま使う。違えば、何が違うかを言って止まる。
- 条件どうしの差と、飛行・接触・打った人の値は、[events の採点](../events/README.md#採点)が別に作る。
- 動画にする視点は `tables` が決める。選び方は [E035 の登録](../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md#動画で見る視点)。`movies` は、採点した予測と同じファイルか、映像の画素がモデルの見たものと同じかを確かめてから描く。
- 通し確認の予測は `--smoke` を付けた時だけ読み、結果にそう書く。付けなければ拒否する。

**種類の違う GPU の結果は、同じ seed でも別のノイズから生成した物。** CUDA の乱数の並びが GPU の並列数で変わるため。誤差を比べるのは、同じ種類の GPU どうしだけにする（[確かめた記録](../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md#追記31-日-1-時台-手元の-9-視点の結果とサーバーとの違いの原因)）。

### 描き直しだけを外した生成と、途中の重みとの比較

`submit.sh … e035 geometry` は、主の生成から描画と、描いた映像を読む Cross Attention だけを外す。投影した点と変位は主と同じに渡す。
`none` は変位もなくなるので、これとは別のもの。同じジョブで、主の生成ももう一度作る。`EVALUATION` は比べる相手の `evaluate` で、終わるまで待つ。
`submit.sh … e035 halfway` は、途中の更新の重みで主と同じ生成をする。重みは学習が上書きするので、先に
`/hpc_share/$USER/data/mono_scene_fm/kept-checkpoints/RUN_ID/step-UPDATES.ckpt` へ置く。更新数・設定・データの目録・学習の commit・SHA-256 のどれかが違えば止まる。
見方と判定は [E035 の登録](../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md#後から足した評価-描き直しだけを外す)。

```bash
python -m src.tasks.mono_scene_fm.selfcorrect.visual --run DIR/result-files --geometry DIR_OF_GEOMETRY/result-files \
    [--halfway DIR_OF_HALFWAY/result-files] --root VERSIONS --frames FRAMES --contacts CONTACTS.json --output OUT \
    [--estimates DIR_OF_GEOMETRY/estimates --events EVENTS.json --moments CHECKPOINT \
     [--halfway-estimates DIR_OF_HALFWAY/estimates]]
```

155 視点・4 通りで約 1.5 分、CPU だけ。読むための `visual.md` と、全部の値の `visual.json` ができる。
`--estimates` は、下の表の全部の歩の推定も測る（約 10 分）。`EVENTS.json` は採点と同じ[イベントの表](../events/README.md)、`CHECKPOINT` は同じ学習のどの重みでもよく、学習データの平均と標準偏差だけを読む。

| ファイル | 中身 |
|---|---|
| `steps.md` | 1 歩目と最後の差、歩ごとの修正の大きさと向き、動きの自然さ、描いた映像を読む歩だけの改善 |
| `steps.json` | 歩ごとの全部の値。長さ 17 の並びで、添字 0〜15 が 1〜16 歩目の推定、16 が採点した予測。形は [steps_summary.py](steps_summary.py) の `document` |
| `rise.md`・`rise.json` | `--halfway-estimates` も渡した時だけ。最後の重みと途中の重みの差を、奥行きと直交、体型の分、クリップごとに分けたもの |

測り方と予想は [E035 の登録](../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md#後から足した評価-歩ごとの推定)。推定が採点した予測のものでない時や、ジョブが測った歩ごとの誤差と違う時も、何も書かずに止まる。
「Geometry だけ」との差は、いつも同じジョブの中でもう一度した主と取る。主の値は `--run` のもの。
2 つのジョブの重みが違う時、もう一度した主の予測か、同じジョブの中で最初の描画より前の歩の誤差が[許す差](steps.py)（ジョブをまたぐ時は `ACROSS`、中は `LIMITS`）を超えて違う時は、何も書かずに止まる。ビット単位で同じだったかは、必ず表に出る。

評価のジョブには、サーバーの run のフォルダにだけ残す物がある。`result-files` に置くと、Drive へ送る間も GPU を持ち続けるため。

| 場所 | 中身 |
|---|---|
| `runs/<run ID>/estimates/<生成>/<集合>/<視点>.npz` | 主・`geometry`・`causes`・`lasting`・`chosen` の生成の、全部の歩の推定 `x̂₁` と最後の `x₁`。どの条件の評価でも残る。先頭の軸が歩。1 つの生成で 1.6 GB。形は [estimates.py](estimates.py) |
| `runs/<run ID>/pictures/<集合>/<視点>/step-04.mp4`（08・12 も） | `geometry` だけ。主の生成が描いた映像（768×448）を、`EVALUATION` の誤差で選んだ最大 30 視点で。**選手が写るので、Drive や公開の場所に置かない** |

### 描き直しの直しが戻る原因と、直しを保つ生成

`submit.sh … e035 causes` は、描き直しの直しが次のステップで戻る原因を分ける 4 つの生成をする。生成の中身と判定の決まりは
[E035](../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md#後から足した評価-描き直しの直しが戻る原因)。

- 全視点の 3 つは、`summary.json` の `result` と、生成ごとの `views.json`。1 度に読む組が終わるたびに書くので、途中で切れても前の組は残る。
- 毎ステップ描く生成は 59 視点だけで、`steps-16-draw-every/views.jsonl` に 1 視点ずつ書く。予定した視点は `summary.json` の `some`。行が足りなければ、途中で切れている。
- 集計は `python -m src.tasks.mono_scene_fm.selfcorrect.cause_tables --run … --geometry … --causes … --output …`。3 つの評価の出力だけを読む。

`submit.sh … e035 lasting` は、描き直しを読んだ後の直しを保つ 4 つの生成をする。重みは同じで、描き直しは主と同じ 3 回。中身・選び方・採用の線は
[E035](../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md#後から足した評価-読んだ後の直しを保つ)。

| 名前 | する事（[sampler.py](sampler.py)） |
|---|---|
| `steps-16-draw-every-4-carried` | 読むステップを、描いた映像なしでも流す。球と骨盤の位置の差を、次に読むまでの出力と最後の出力に足す。状態・投影・描く映像には入れない |
| `steps-16-draw-every-4-held-drawn` | 描いた映像を次に描くまで毎ステップ読む。投影も描いた時の推定のまま |
| `steps-16-draw-every-4-held-moving` | 同じで、投影は今の推定と、描いた時からのずれ |
| `steps-4-draw-every` | 4 ステップ。1・2・3 の後に描き、2・3・4 で読む |

- 1 視点を 1 度読んで 4 つを続けて流し、001 の val が終わると `views.json` を書いてから 006 へ進む。
- `carried` の `views.json` の `before` は、足す前の経路。主と同じ計算なので、表はこれを主として使い、`--geometry` の主と同じかも確かめる。
- 全部のステップの推定は、サーバーの `runs/<run ID>/estimates/` に残る（1 つの生成で 1.6 GB、`steps-4` は 0.5 GB）。`carried` の足す前の推定は、その中の `before/`。

```bash
python -m src.tasks.mono_scene_fm.selfcorrect.lasting_tables --lasting DIR/result-files \
    --geometry DIR_OF_GEOMETRY/result-files --output OUT   # 001 だけ終わったジョブは --partial を足す
```

#### 選んだ生成を D・E にも当てる

`submit.sh … e036-d evaluate RUN_ID chosen GENERATION`（E を A と一緒に学習した時は `--trained-in e036-ae` も）は、上の表の 1 つだけを生成する。
どれを当てるかの決まりは [E036 の登録](../../../../knowledge/research/4891-qwen4-fm/experiments/E036.md#c-で選んだ生成を-de-にも当てる)。

- D と E だけが受ける。描かない A と、4 つに入っていない名前は、投入の前に断る。C は `lasting` で 4 つとも作る。
- `carried` なら、足す前の経路（主と同じ計算）の誤差も `views.json` の `before` に出る。
- 主の採点（上の `tables`）はこの出力を読まずに止まる。並べるのは [events の採点](../events/README.md#選んだ生成の採点)だけ。

A100 が空かない時は、`python -m src.tasks.mono_scene_fm.selfcorrect.local` が、手元の GPU で 9 視点を先に流す（training queue から）。
要る物は、サーバーと同じ版の torch（重みがこれに結び付いている）、CUDA 版の nvdiffrast、入力と教師、映像と特徴の版の `manifest.json` と `version.json`、動画、学習の終わった重み、エンコーダ。
表は出力の `local.md`。

### 5,000 更新ごとの重みの曲線

`submit.sh … e035 curves` は、残してある 10 個の重みを同じ視点で測る。学習はせず、数だけを残す。測る物と判定の決まりは
[E035.md](../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md#検証の損失が上がった原因の調査) に登録した。

- 重みの更新数と SHA-256 は [e035-curves.json](../configs/e035-curves.json)。どれか 1 つでも無いか違えば、何も測らずに止まる。
- 始めに、学習の検証と同じ計算をして `metrics.jsonl` の値と比べる（`check.json`）。許す差を超えたら止まる。
- `views.jsonl` は 1 視点 1 行で、10 個の重みの値が全部入る。1 視点ごとに書くので、途中で止まっても使える。

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.selfcorrect.curve_tables RUN/result-files OUT \
    --geometry DIR_OF_GEOMETRY/result-files  # 途中で止まったジョブは --partial を足す
.venv/bin/python -m src.tasks.mono_scene_fm.selfcorrect.curve_details RUN/result-files DETAILS
```

`--geometry` を渡すと、最後の重みの生成が「Geometry だけ」の評価と同じかを確かめ、違えば何も書かない。

## 計時

```bash
python -m src.tasks.mono_scene_fm.selfcorrect.timing \
    --allmatch /hpc_share/$USER/data/mono_scene_fm/allmatch-v1 --checkpoints /hpc_share/$USER/ckpt --output DIR
```

`DIR/network.json` を、1 つ測るごとに書き直す。`plain.mean` は、測った 60 更新を長さと組の種類で
あてはめて求めた、学習全体での平均。`largest_worst` は最も大きい視点で 4 組とも描画を使う時で、
入らなければ `too_large` に理由が残る。
`--compile` を付けると `compiled` も測る。同じ 60 更新を 2 周する。2 周目の `updates_with_new_graphs` が 0 でなければ、長さが変わるたびに作り直している。
