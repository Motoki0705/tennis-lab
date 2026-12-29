# 1本の動画から3D

学習・評価のデータに入っていない動画1本を、録画ずみのモデルで3Dにする。教師は使わない。

条件: 16:9・一定のコマ数・1920×1080 以下・固定カメラ・コートの手前側から撮影・カットなし。形とコマ数が違う動画、校正が上限を超えた動画は止まる。カットは調べないので、先に目で確かめる。

| 段階 | 場所 | すること | できるもの |
|---|---|---|---|
| `prepare DIR VIDEO` | CPU | 1920×1080 への拡大（1回だけ）と、先頭・中央・最後の3コマでの校正 | `video.mp4`・`video.json`・`court.json`・`court-*.png` |
| `observe DIR --output OUT` | A100 | 人物の検出、ViTPose-H、CLIP-ReID、球の検出（`i935` と `a1024`） | `OUT/observations/`・`OUT/ball.npz` |
| `table DIR --observed OUT` | CPU | 選手の選別（各側1人、`--per-side 2` でダブルス）と 30 Hz の入力表 | `inputs.npz`・`inputs.json` |
| `generate DIR --output OUT` | A100 | V-JEPA の特徴と、モデル × 生成 seed の3D | `OUT/MODEL/seedN.npz`・`noiseN.npy` |
| `selfcorrect DIR --evaluation E --output OUT` | A100 | E035 の3D。`observe`・`table` は要らない | `OUT/e035-selfcorrect/seedN.npz`・`noiseN.npy`・`OUT/summary.json` |
| `post2 DIR --scenes OUT --output P --ankles W` | CPU | 固定の後処理 | `P/MODEL/seedN.npz` |

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.video prepare DIR VIDEO
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh submit video observe NAME   # サーバー
.venv/bin/python -m src.tasks.mono_scene_fm.video table DIR --observed OUT
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh submit video generate NAME RUN MODEL...  # サーバー
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh submit video selfcorrect NAME RUN  # サーバー、E035 の評価の RUN
```

サーバーでは `DIR` は `/hpc_share/$USER/data/mono_scene_fm/videos/NAME`。結果は Drive に写さず、run の `result-files` だけに残す。

- **校正**は [E026](../../../../knowledge/research/4891-qwen4-fm/experiments/E026.md) の方法と上限のまま。上限は幅 1280 の画素で決めたので、その幅に直して比べる。1つでも外れると後の段階は動かない。`court-*.png` で線の重なりを目で確かめる。
- **人物と球**は `match_001` と同じ重みと規則。追跡の時間の規則には、動画のコマ数を渡す。球の検出器の8コマの窓は元のコマ数のまま使う（`match_001` は 59.94 fps）。
- **使わない列**は、[明治の1対1](../multiview/README.md)と同じくマスクする。後処理も、使わない列の予測を選手の代わりにしない。
- **モデル**は、終わった評価の run（`RUN`）と実験の名前（`MODEL`、1つ以上）で選ぶ。評価の `summary.json` から設定・データの記録・重みの SHA-256 を読む。`--check web_003` は、同じ評価の Web val 1本の特徴と予測を、画像から作り直して保存ずみのものと比べる。
- `noiseN.npy` は、生成の最初に入れた球の雑音（m）。結果に残った割合を測るために置く。
- **`selfcorrect`**（[E035](../../../../knowledge/research/4891-qwen4-fm/experiments/E035.md)）が使うのは `video.mp4`・`video.json`・`court.json` と、各側の人数だけ。検出は読まず、後処理もしない。画素の読み方、特徴の窓、描き直しは学習と同じコード。重みは、終わった評価（`e035 evaluate` の run）が採点したもの（EMA）で、SHA-256 を確かめる。作業の置き場所は E035 の `TENNIS_MEIJI_IA_ROOT` にする。
  - 先に、その評価の `match_001` の一番短い1本を作り直す。特徴が保存ずみの版と、3Dが評価の予測と合わなければ、全部を保存した後に失敗で終わる。
  - **選手の枠が `generate` と違う。** E035 の1対1は、学習と同じく必ず枠 0（手前）と 2（奥）。`table` の枠は左右でも決まるので、奥の選手が枠 3 のことがある。比べる時は `player_slots` を見て合わせる。空の枠には学習データの平均が入っている。
