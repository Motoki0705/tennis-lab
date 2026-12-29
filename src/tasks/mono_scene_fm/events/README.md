# 打球・バウンド・ネット接触の一覧

[比較の方針](https://github.com/Motoki0705/tennis-lab/issues/4891#issuecomment-8171252556)の条件 D・E の教師と、全条件の採点に使う接触を扱う。
いまあるのは、記録済みの接触を読む [sources.py](sources.py) と、足りない所を数える [inventory.py](inventory.py)。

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
