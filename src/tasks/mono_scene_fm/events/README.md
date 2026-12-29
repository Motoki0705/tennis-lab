# 打球・バウンド・ネット接触の一覧

[比較の方針](https://github.com/Motoki0705/tennis-lab/issues/4891#issuecomment-8171252556)の条件 D・E の教師と、全条件の採点に使う接触を扱う。
いまあるのは次の5つ。イベント表そのものは、まだ無い。

| ファイル | 役割 |
|---|---|
| [sources.py](sources.py) | 記録済みの接触を1つの形で読む |
| [inventory.py](inventory.py) | 足りない所をクリップごとに数える |
| [tasks.py](tasks.py) | AI が映像で見る接触と打球を、画像を見る前に選んで書く。3Dの測り方は [native.py](native.py) |
| [sheets.py](sheets.py) | 選んだ所の映像を並べる。規則の答え・距離・選んだ理由は描かない。選手の記号は打球ごとに無作為 |
| [looks.py](looks.py) | 帯とページを作り、読んだ判定を検査して時刻つきで残す |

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

| ファイル（`issue-4891-events/looks/v2/`） | 中身 | SHA-256 |
|---|---|---|
| `tasks.json` | 接触 788 件、打球者 309 件 | `8597a60d80e9672c3359f6ae8307f739798233a46635958763e4caa38488d761` |
| `judged.jsonl` | 1回目の判定。全部の札 | `f003fa76b9181ef02f6ab027150c29a12d7a5ab96c0a3f5a585e97eff4a081d2` |
| `judged-2.jsonl` | 2回目の見直し 48 件（1回目で決まらなかった物・幅の広い物・手が不明だった物）。拡大した3視点で読み、理由つき | `d8e8fe3a26394b0b8afa44a249107f867e8bf0c670e6ddf0719d138a6dbf3bb4` |

2回とも決まらなかったのは `T134`（match_001-clip_029、球が画面の外へ出る）だけ。
