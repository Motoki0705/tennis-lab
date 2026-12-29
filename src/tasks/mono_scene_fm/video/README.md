# 1本の動画から3D

学習・評価のデータに入っていない動画1本を、録画ずみのモデルで3Dにする。教師は使わない。

条件: 16:9・一定のコマ数・1920×1080 以下・固定カメラ・コートの手前側から撮影・カットなし。形とコマ数が違う動画、校正が上限を超えた動画は止まる。カットは調べないので、先に目で確かめる。

| 段階 | 場所 | すること | できるもの |
|---|---|---|---|
| `prepare DIR VIDEO` | CPU | 1920×1080 への拡大（1回だけ）と、先頭・中央・最後の3コマでの校正 | `video.mp4`・`video.json`・`court.json`・`court-*.png` |
| `observe DIR --output OUT` | A100 | 人物の検出、ViTPose-H、CLIP-ReID、球の検出（`i935` と `a1024`） | `OUT/observations/`・`OUT/ball.npz` |
| `table DIR --observed OUT` | CPU | 選手の選別（各側1人、`--per-side 2` でダブルス）と 30 Hz の入力表 | `inputs.npz`・`inputs.json` |
| `generate DIR --output OUT` | A100 | V-JEPA の特徴と、モデル × 生成 seed の3D | `OUT/MODEL/seedN.npz`・`noiseN.npy` |
| `post2 DIR --scenes OUT --output P --ankles W` | CPU | 固定の後処理 | `P/MODEL/seedN.npz` |

```bash
.venv/bin/python -m src.tasks.mono_scene_fm.video prepare DIR VIDEO
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh submit video observe NAME   # サーバー
.venv/bin/python -m src.tasks.mono_scene_fm.video table DIR --observed OUT
bash src/tasks/mono_scene_fm/scripts/meiji/submit.sh submit video generate NAME RUN MODEL...  # サーバー
```

サーバーでは `DIR` は `/hpc_share/$USER/data/mono_scene_fm/videos/NAME`。結果は Drive に写さず、run の `result-files` だけに残す。

- **校正**は [E026](../../../../knowledge/research/4891-qwen4-fm/experiments/E026.md) の方法と上限のまま。上限は幅 1280 の画素で決めたので、その幅に直して比べる。1つでも外れると後の段階は動かない。`court-*.png` で線の重なりを目で確かめる。
- **人物と球**は `match_001` と同じ重みと規則。追跡の時間の規則には、動画のコマ数を渡す。球の検出器の8コマの窓は元のコマ数のまま使う（`match_001` は 59.94 fps）。
- **使わない列**は、[明治の1対1](../multiview/README.md)と同じくマスクする。後処理も、使わない列の予測を選手の代わりにしない。
- **モデル**は、終わった評価の run（`RUN`）と実験の名前（`MODEL`、1つ以上）で選ぶ。評価の `summary.json` から設定・データの記録・重みの SHA-256 を読む。`--check web_003` は、同じ評価の Web val 1本の特徴と予測を、画像から作り直して保存ずみのものと比べる。
- `noiseN.npy` は、生成の最初に入れた球の雑音（m）。結果に残った割合を測るために置く。
