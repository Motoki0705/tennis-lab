# 打球・バウンド・ネット接触の一覧

[比較の方針](https://github.com/Motoki0705/tennis-lab/issues/4891#issuecomment-8171252556)の条件 D・E の教師と、全条件の採点に使う接触を扱う。
使うのは[イベント表](#イベント表) `allmatch-events-v1`。ほかは、その表を作るための道具。

| ファイル | 役割 |
|---|---|
| [sources.py](sources.py) | 記録済みの接触を1つの形で読む |
| [inventory.py](inventory.py) | 足りない所をクリップごとに数える |
| [tasks.py](tasks.py) | AI が映像で見る接触と打球を、画像を見る前に選んで書く。3Dの測り方は [native.py](native.py) |
| [sheets.py](sheets.py) | 選んだ所の映像を並べる。規則の答え・距離・選んだ理由は描かない。選手の記号は打球ごとに無作為 |
| [looks.py](looks.py) | 帯とページを作り、読んだ判定を検査して時刻つきで残す |
| [readings.py](readings.py) | 残した判定と、突き合わせた後に決めた物を読む |
| [table.py](table.py) | 記録と判定を合わせて、イベント表を作る。読むのは `read` |
| [measure.py](measure.py) | 教師の球と手首を、接触と飛行のところで測る。接触の位置・速度・手首は、損失（[contacts.py](../selfcorrect/contacts.py)・[physics.py](../selfcorrect/physics.py)）の計算をそのまま使う |
| [values.py](values.py) | 測った量から、[登録した規則](../../../../knowledge/research/4891-qwen4-fm/experiments/E036-values.md)で設定の値を決める |
| [tables.py](tables.py) | 全部の量の表、外した理由、両端の値、ヒストグラム |
| [scores.py](scores.py) | 採点。1つの視点の予測について、飛行中・接触の近く・接触の前後の球と、打った人の手を測る。数値の定義と定数はここだけにある |
| [detections.py](detections.py) | 採点。モデルが出した接触と打った人を、イベント表と突き合わせる |
| [chosen.py](chosen.py) | 採点。C で選んだ生成を当てた時に、並べてよい物と、読む人への注意 |
| [compare.py](compare.py)・[report.py](report.py) | 条件 A〜E を並べ、[E036 の比べ方](../../../../knowledge/research/4891-qwen4-fm/experiments/E036.md#b-の取りやめ)の差と区間を出す／それを読む文書にする |

## イベント表

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.events.table --inputs "$INPUTS" --teacher "$TEACHER" --looks "$OUT/looks/v3" \
  --match001 data/tennis_multiview/matches/match_001/ai_annotation/ball_events --imports "$IMPORTS" --output "$OUT/table/v3/allmatch-events-v1.json"
```

`issue-4891-events/table/v3/allmatch-events-v1.json`、SHA-256 `da28e5aea3e514abfd4e5d1471605e7d72fcb46a6fa7a59ab9d7940a408a9dc9`。
`table/v2/`（`f0f295e6…`）は、`views` に `ball_estimated` がないほかは同じ物。
`table/v1/`（`36fdc346…`）は、[記録した側が迷った接触](#迷いのあった接触)を見直す前の物。
train 174 クリップ（打球 864・バウンド 713・ネット 79、飛行 1,435、確認済み 1,389 秒）と、
val 48 クリップ（001 の 11 本と 006 の 37 本。打球 177・バウンド 141・ネット 18）。

時刻は全部 cam0 の元のコマ（60000/1001 Hz、小数）。クリップごとに次を持つ。

| 項目 | 意味 |
|---|---|
| `known` | 種類ごとに、漏れなく見た区間。トスのリリースから、最後の接触の6コマ後まで。**外は「不明」で、「接触なし」ではない** |
| `ends` | 各プレーの `known` をどこまで延ばしたかと、その理由。もっと手前で切った所もここで分かる |
| `flights` | 続く2つの接触の間。プレーをまたがない。トスは入らない |
| `events` | 接触。下の表 |
| `disorder` | 接触がないのに、教師の3Dの球が乱れている所と理由。統計から外す |
| `views` | 視点ごとの、30 Hz の各コマの `cam0_frame` と `half_turn`。`ball_estimated` は、教師の球が橋渡しで補った点であるコマの番号（`cam0_frame` の添字、0 から）。重みのある球のうち、残りは全部 `ball_direct` |

| 接触の項目 | 意味 |
|---|---|
| `frame_sigma` | 時刻の不確かさ（コマ）。映像で読んだ物は、読んだ幅 ÷ √3（下限 0.2）。記録のままの物は、その試合で2人目が読んだ時刻との差の RMS（0.41〜0.73） |
| `confidence` | `high`: 記録と映像の読みが2コマ以内で一致。`medium`: どちらか1つだけ、または食い違いを見直して決めた物。`low`: 記録した側が迷い、まだ見直していない物。いまは 0 件 |
| `evidence` | 判定の札、`settled`（突き合わせの後に見直した）、`record`（記録のまま） |
| `source` | 全部 `ai`。計算だけの接触は、全部を映像で読み直した。`recorded_as` が元の出所 |
| `side`・`hitter` | cam0 から見た側と、cam0 の選手枠。反対側のカメラと左右反転は、読む側で直す |
| `hitter_source` | `singles`（その側に1人）、`ai`（映像だけで判定）、`rule`（球との距離の規則） |
| `hand`・`hand_source` | ラケットを持つ手。`shot` はその打球、`player` は同じ選手のほかの打球で見た |
| `stroke`・`stroke_source` | `ai` は見た物、`order` は順番から決めた物（最初の打球はサーブ、バウンドの後はストローク） |

`hitter` の枠は、反対側のカメラではダブルスで `3 − 枠`、シングルスで `2 − 枠` になる（795 視点の全部の打球で、同じ選手を指すことを確かめた）。

## 数える

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.events.inventory --inputs "$INPUTS" --lock "$TEACHER/inputs-lock.json" \
  --match001 data/tennis_multiview/matches/match_001/ai_annotation/ball_events --imports "$IMPORTS" --output "$OUT"
```

`INPUTS` は [allmatch-fm-v1](../allmatch/README.md) の `inputs`、`TEACHER` は採用版の教師、`IMPORTS` は `match_NNN/<クリップ>.json` の取り込み用の注釈。
`OUT` に、クリップごとの `clips.csv`、試合ごとの `matches.csv`、読んだファイルの SHA-256 を書く。

| 出所 | 試合 | 決め方 |
|---|---|---|
| `ai` | 001・002・003・007、006 の追加14本 | AI が全カメラの映像を見た注釈。人が時刻を確かめた記録はない |
| `computed` | 004・005、006 の最初の23本 | 球の3Dの折れ目からの計算。映像では確かめていない。**球の物理の統計や、球に当てはめた物の答え合わせに使うと循環する** |

- 時刻は cam0 の元のコマ（60000/1001 Hz）。ほかの視点の時計は、採用版の教師の `cam0_frame` にある。
- **`near`・`far` は cam0 から見た側に直してある。** 注釈の `player_hint` は、注釈者が選んだ `reference_camera` から見た側で、cam0 と逆のことがある。
- 数えるのは、プレーの区間（トスのリリースから最後の接触まで）の中の、プレー中の球の接触だけ。区間は教師と同じ `intervals.json` から読み、
  接触の一覧が教師を作った時と違えば止まる。区間の外は、接触がないとは言えない。
- `coarse` は、時刻の幅が ±2 コマ（30 Hz で ±1）を超えるか、球が見えていない接触。
- match_001 の test クリップは開かない（入力表にあるクリップだけを読む）。

## 映像で見る所を選ぶ

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.events.tasks --inputs "$INPUTS" --teacher "$TEACHER" \
  --match001 data/tennis_multiview/matches/match_001/ai_annotation/ball_events --imports "$IMPORTS" --output "$OUT/tasks.json"
```

`moments` は接触の有無と時刻、`hitters` はダブルスの打球者と使用手を見る一覧。選び方は [tasks.py](tasks.py) の先頭にある。
**`tasks.json` の `why` と `group` には、規則で決まらなかった打球かどうかが出る。判定を保存するまで、判定する側は開かない。**

## 判定する

```bash
LOOKS=".venv/bin/python -m src.tasks.mono_scene_fm.events.looks --tasks $OUT/tasks.json"
$LOOKS draw --inputs "$INPUTS" --teacher "$TEACHER" --output "$OUT/strips"
$LOOKS pages --strips "$OUT/strips" --output "$OUT/pages"
$LOOKS keep --lines lines.txt --output "$OUT/judged.jsonl"
```

`lines.txt` の書き方は [looks.py](looks.py) の先頭にある。同じ札は2回判定できない。直す時は `keep --corrects judged.jsonl` で、理由をつけて別のファイルに書く。
画像の 0 は、記録の時刻から ±2 コマの乱数でずらしてある。だから、読んだ時刻は記録の時刻の写しではない。

2026-12-29 の判定。規則の答え・既存の判定・記録の時刻と突き合わせる前に固定した。

| ファイル（`issue-4891-events/looks/v3/`） | 中身 | SHA-256 |
|---|---|---|
| `tasks.json` | 接触 812 件（後の 24 件は[迷いのあった接触](#迷いのあった接触)）、打球者 309 件 | `13287e74e9599badb7af78d513b4418d641c889b8c0633502f17d4cf29b4b859` |
| `judged.jsonl` | 1回目の判定。全部の札 | `69d233052444a95d66a9c6bb80721cff57d2aa019dc2fb814f6710da8ed868a7` |
| `judged-2.jsonl` | 2回目の見直し 48 件（1回目で決まらなかった物・幅の広い物・手が不明だった物）。拡大した3視点で読み、理由つき | `d8e8fe3a26394b0b8afa44a249107f867e8bf0c670e6ddf0719d138a6dbf3bb4` |

2回とも決まらなかったのは `T134`（match_001-clip_029、球が画面の外へ出る）だけ。

## 突き合わせ

判定を固定した後に、記録・規則・既存の判定と比べた。差は「判定 − 記録」、単位は cam0 のコマ。

| 選んだ理由 | 件数 | 種類が一致 | 差の平均 | 差の標準偏差 | 絶対値の 95% 点 |
|---|---:|---:|---:|---:|---:|
| 比べるために選んだ 002・003・007 | 60 | 60 | −0.03 | 0.47 | 0.9 |
| 最後の接触（train / val） | 163 / 24 | 160 / 24 | 0.00 / 0.17 | 0.57 / 0.67 | 1.1 / 1.5 |
| 001 で、3Dの球と 1.5 コマより離れていた物（train / val） | 119 / 39 | 116 / 38 | −0.27 / −0.62 | 1.19 / 1.38 | 2.2 / 2.4 |
| 計算だけだった 004・005 / 006 の最初の23本 | 261 / 108 | 252 / 106 | 0.09 / 0.11 | 0.74 / 0.53 | 1.1 / 0.7 |

- **計算だけの接触には、漏れたバウンドが13件と、4〜26 コマずれた打球が5件あった。** 映像で読んで直した。
- 記録のない3Dの折れ目 14 か所は、接触なし 8、ネット 2、打球 4（うち 2 は記録済みの打球）。
- ネットの上端から 10 cm 以内を通って記録がなかった 58 回のうち、球の速度の変化で決まらない 7 回を映像で見た。触れた物はなかった。
- 打球者: 距離の規則が決めた 155 本（train の抽出 117、001 val 38）は、映像の判定と全部一致した。規則が決めない train の 132 本は、映像で全部決まった。
- 001 val の 60 本は、既存の判定（`visual_hitters.json`）とも全部一致した。ただし clip_002・024・063 では、`player_identity.json` の選手の番号が採用版の教師の番号と入れ替わっている。**番号で突き合わせる時は服装で確かめる。**

食い違いと漏れは、大きくした帯で見直して次に残した。書き方は [readings.py](readings.py) の先頭。

| ファイル | 中身 | SHA-256 |
|---|---|---|
| `settled.jsonl` | 見直して決めた接触 37 行（うち、表に入れない物 10 行） | `9f665adaf224cd3d92f4a071e1519c59acc22747cfa900f4bcf8201c2d8fa3cf` |
| `strokes.jsonl` | 順番だけでは決まらない打球の種類 16 行 | `4f6539096c7cb309ca529c2a74c370cc9cb3a77b7f1c5c2ffecfb70056e1c4e3` |
| `players.jsonl` | 選手がラケットを持つ手 67 行 | `cb74b22d49b5895872e8290f2911ec386e5eb32080eafcf973bca3e1f9ed1e8d` |
| `spans.jsonl` | 確認済みの区間の例外 15 行 | `bdb0d2128b20c6296a43a1acc5fc388eaee8e376ebf6fefe5911983b546c0e57` |

### 迷いのあった接触

記録した側が迷った 17 件を、迷いのない 8 件と混ぜて、拡大した3視点で読み直した。読み取りは、記録の時刻や迷いの有無と突き合わせる前に固定した（`looks/v3/doubtful/`）。

- 16 件（train 15、val 1）は、記録と同じ種類で、差は 1.5 コマ以内。読んだ時刻に直して `high` にした。混ぜた 8 件の差は 0.6 コマ以内。
- match_003-clip_004 の最後の接触（232 コマ）だけは、ラケットと床のどちらが先か決められない。教師から外し、`known` を 6 コマ手前の 226.5 で切った。

## 設定の値と統計

学習の6試合だけを使う。`copied.json` は、2D点が曲線から描かれた飛行の一覧。`views.json` は、視点ごとの1視点抜きの復元のずれ・再投影誤差・時計のずれ。

```bash
python -m src.tasks.mono_scene_fm.events.values --teacher "$TEACHER" --table "$TABLE" \
  --copied copied.json --clock-error 0.038 --output "$OUT/statistics/v2"   # 3プロセスで約4分
python -m src.tasks.mono_scene_fm.events.tables --values "$OUT/statistics/v2" --table "$TABLE" \
  --copied copied.json --views views.json --output "$OUT/statistics/v2/tables"
```

`values.json` は値ごとに、出発点・決まった値・その理由の統計。`contacts.csv`・`flights.csv` は1行が1つの接触・飛行。結果と値の案は、規則と同じファイルにある。

## 採点

評価の出力（`result-files`）を手元に取り、CPU で行う。155視点・5条件で2〜3分の見込み（155視点・4条件の仮の予測で50秒、参考の E005・E029 に1分）。

```bash
python -m src.tasks.mono_scene_fm.events.compare --runs A/result-files B/result-files C/result-files … \
  --root VERSIONS --inputs INPUTS --frames FRAMES --events "$TABLE" --output OUT \
  [--reference E005 E029 --data data --skeletons … --balls … --weights nets.pt]
```

- どの条件かは、評価の `summary.json` から決まる。ある条件だけでも動き、両方がそろった差（C−A・D−C・E−D）が出る。出ない差は、理由と一緒に「条件の差」の表に残る。B は学習していないので、B−A と C−B は測れない。`VERSIONS` などは [selfcorrect の採点](../selfcorrect/README.md#採点と動画)と同じ。
- 読むのは主の生成（16歩・4歩ごと）だけ（[選んだ生成](#選んだ生成の採点)は別の表）。主の指標は、その採点と同じ関数で計算し、評価のジョブが GPU で採点した値と合わなければ止まる。
- `OUT/compare.md` に、測り方の説明と表がある。`hands.png` は、001 の打球ごとの、球から打った人の手とほかの選手の手までの距離。全部の値は `compare.json`、視点と接触ごとの値は `views.json`、検出の数え方の元は `said.json`。
- 全条件を、同じ接触・同じ時刻・同じ定数で測る。定数（許容帯・抗力・半径・差分の幅）は[学習の統計で決めた値](../../../../knowledge/research/4891-qwen4-fm/experiments/E036-values.md)で、成績を見て変えない。
- 検出のしきい値だけは、D・E の学習の後に、条件と種類ごとに 001 の val で決まる。規則は `detections.best_threshold`。006 では選ばない。001 の表は、1クリップ抜きで選んだしきい値での値を先に、全部で選んだ値を参考に出す。
- 連続値は、視点をクリップの中で平均し、クリップを等しい重みで平均する。検出は、クリップごとに視点を平均した数を足してから割る。

### 選んだ生成の採点

[C で選んだ生成を D・E にも当てる時](../../../../knowledge/research/4891-qwen4-fm/experiments/E036.md#c-で選んだ生成を-de-にも当てる)だけ使う。主の比較を先に、同じ版のコードで作る。

```bash
python -m src.tasks.mono_scene_fm.selfcorrect.lasting_tables --lasting C_LASTING/result-files --geometry C_GEOMETRY/result-files --output CHOICE
python -m src.tasks.mono_scene_fm.events.compare --runs A/result-files C_LASTING/result-files D_CHOSEN/result-files E_CHOSEN/result-files \
  --root VERSIONS --inputs INPUTS --frames FRAMES --events "$TABLE" --chosen CHOICE --main MAIN --output OUT
```

- どの生成を読むかは、`CHOICE/lasting.json` の採用された 1 つで決まる。採用なしなら止まる。C の評価は、選ぶのに使った物と同じでなければ止まる。
- `MAIN` は、同じ重みの主の比較（`--chosen` なしの `OUT`）。`compare.md` の始めに、主と選んだ生成の 3 指標を必ず並べる。重み・入力・採点のコードが違えば止まる。
- 違う生成どうしは並べない。例外は A で、主の生成のまま並べ、表にそう書く。
- 検出のしきい値は、選んだ生成の出力に同じ規則をもう一度当てて決める。
