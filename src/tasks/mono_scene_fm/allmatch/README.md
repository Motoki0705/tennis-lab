# 全試合の単眼入力（match_001〜007）

[inputs.py](inputs.py) の `allmatch-fm-v1` は、採用版の教師と同じ 795 視点（train 640、val 44、
match_006 の val 111）の入力表。1行は1つの動画のことだけを持つ: 動画の SHA-256、時刻と K/R/t の
NPZ（採用版と同じバイト列）、試合、分割、片側の人数。片側の人数は試合の形式で、001〜003 がダブルス
（2人）、004〜007 がシングルス（1人）。複数カメラの結果（`player_slots`、球のコマ数など）は入れない。
`adopted.rows` に、元の行の SHA-256 だけを残す。match_008 は入らない。

004・005 と、006 の最初の23クリップのクリップ名は `video_000`・`video_001`・`video_002` のまま。

サーバーの置き場所は `/hpc_share/$USER/data/mono_scene_fm/allmatch-v1/`。`inputs/` と、元の動画への
ハードリンクの `videos/media/<クリップ>/<カメラ>.mp4` を置く。

## 抽出

映像特徴・球・人物の入力がまだない 410 視点（002・003・007 と、006 の追加14クリップ）だけを読む。
`PART` は試合か、クリップ単位で長さをそろえた分割（`match_003-1of2` など）。
サーバーの、コミット済みでクリーンな checkout から1つずつ投入する。手元の `scripts/meiji_ia.py submit` から
送るときは、`plan` が出すコマンドの、最後の `bash src/...` から後ろだけを渡す。

```bash
export TENNIS_MEIJI_IA_ROOT=/hpc_share/$USER/main-4891
entry=src/tasks/mono_scene_fm/scripts/meiji/submit.sh
bash "$entry" submit allmatch vjepa match_002
bash "$entry" submit allmatch ball match_002 [前の run ID]
bash "$entry" submit allmatch people-trial match_003-clip_020
bash "$entry" submit allmatch people match_002-1of2 [前の run ID]
```

| 種類 | 出力 | 止まった後 |
|---|---|---|
| `vjepa` | `/hpc_share/$USER/data/mono_scene_fm_features/allmatch-<PART>-vjepa21-g-v1` に直接書く | 同じコミット・同じ `PART` で再投入。終わった例は照合だけ |
| `ball` | run の `result-files/` に1視点1ファイル | 前の run ID を渡すと、終わった視点を照合して写す |
| `people` | run の `result-files/observations/<クリップ>` | 前の run ID を渡すと、終わった成分を写して再利用 |

`vjepa` は match_001 の特徴と、重み・コード・設定・torch が同じでなければ最初の例の前に止まる。
`people` は match_001・004〜006 と同じ重みの DINO と ViTPose-H（PyTorch fp16）。match_006 は観測が
あるので対象外。`people-trial` は `cost.json` に、段ごとの単価と 002・003・007 の合計時間の見込みを書く
（[people_cost.py](people_cost.py)）。

## 骨格・球・教師の版

抽出が終わったら、手元で3つの版を作る。どれも `inputs/` の全 795 視点を求め、1つでも欠けていれば
出力を残さずに止まる。`--only video_000 match_001-clip_066` を付けると、その記録・クリップだけの版になる
（見るためのもので、学習は始まらない）。

```bash
export OMP_NUM_THREADS=1 PYTHONPATH=.
A=outputs/mono_scene_fm/allmatch/allmatch-fm-v1/inputs V=outputs/mono_scene_fm/allmatch/<版の名前>
run() { .venv/bin/python -m "src.tasks.mono_scene_fm.allmatch.$@"; }
run skeletons --inputs $A --stores <人物の観測>... --aflink ckpt/person_tracking/AFLink_epoch20.pth \
  --output $V/skeletons
run balls --inputs $A --meiji3-inputs <meiji3-fm-v1/inputs> --match001 <m001-ball-i935-v1> \
  --meiji3 <meiji3-fm-v1/balls-i935> --detections <result-files>... --method i935 --output $V/balls-i935
run teacher --inputs $A --adopted <teacher-20261228-v1/teacher> --skeletons $V/skeletons --output $V/teacher
run data $V --inputs $A
```

最後の `data` は、映像特徴なしで全視点を読み、試合ごとの時刻数・重みの合計・教師の並べ替えの件数・
train だけから求めた統計を出す。サーバーでは `allmatch-v1/` の下に `skeletons/`・`balls-i935/`・`teacher/` を置く。

- 骨格（[skeletons.py](skeletons.py)）: 001 の枠は、採用版の校正で割り当て直す。E033 が読む 001 の骨格は変わらない。
- 前からある特徴と球（[earlier.py](earlier.py)）: 動画の SHA-256、コマ番号、PTS がすべて同じ視点だけを引き継ぐ。
- 教師（[teacher.py](teacher.py)）: 入力の枠は直さず、教師の側を視点ごとに1つの並びで入力の枠に合わせる。
  正解を見て名前を合わせる処理なので、`manifest.json` の `slots` に、並べ替えた視点、決められず元の並びのままにした側、
  1人が2つの枠に入っている側の数と名前が残る。評価用の行には、推定で足した球が入らない。
- シングルスで出場していない枠は `player_slots` が偽になり、モデルの注意から外れ、損失と評価の重みも0になる。
  出場していて検出できない枠は `player_slots` が真のままで、関節の有効フラグだけが0になる。

## 学習と評価（E034）

`e034-allmatch-b` は `e033-b`、`e034-allmatch-c` は `e033-ms` と、データと更新数だけが違う。末尾 `-43` は seed 43。

```bash
entry=src/tasks/mono_scene_fm/scripts/meiji/submit_fm.sh
bash "$entry" submit time-group allmatch-v1 2 --feature-placement pinned e034-allmatch-b
bash "$entry" submit train-group allmatch-v1 2 --feature-placement pinned e034-allmatch-b e034-allmatch-c
bash "$entry" submit evaluate-group allmatch-v1 1 e034-allmatch-b@<run ID> e034-allmatch-c@<run ID>
```

train の特徴は 508 GB で、ジョブの 256 GB に入らない。[placement.py](placement.py) が、入らない分をローカルディスクに残す。
001・004・005 の特徴は `/var/tmp` にあるのでそのまま読み、足りない分は `/hpc_share` から
`/var/tmp/$USER/mono_scene_fm_disk/` へ写す（1本で約 79 GB、2本並列で約 94 GB）。

- 残す例は、大きさと並列数だけで決まる。例の順番と値は、どこに置いても変わらない。
- 写しも元のファイルも SHA-256 を全件照合してから使う。空きが 50 GB を割るなら、写す前に止まる。
- 学習中は [disk.py](../training/disk.py) が次の例を先に読み、使う直前にもう一度照合する。読めない・変わったときは例外で止まり、
  `/hpc_share` へは切り替えない。
- `metrics.jsonl` の `disk_bytes`・`disk_seconds`・`disk_wait_seconds`・`disk_reads_ahead` と、`summary.json` の `disk` に、
  読み出しの量・速度・待ち時間が出る。
- 写しは次のジョブが照合して再利用する。E034 が終わったら `/var/tmp/$USER/mono_scene_fm_disk/` を消してよい。

評価は 001 の val 44 視点と、学習に使わない match_006 の 111 視点を、別のディレクトリと別の表に出す。両方の平均は出さない。
006 は 004・005・007 と同じ場所・同じカメラで撮ったので、「未学習の試合」であって「未知の撮影環境」ではない。
結果の `names` に、教師を並べ替えた視点、予測を並べ替えた視点、クリップの途中で人が入れ替わった視点の数が出る（[score.py](score.py)）。

## 読み出し速度

[read_speed.py](read_speed.py) は GPU を使わず、1プロセス・合計 60 GB 以下で、`/var/tmp` と
`/hpc_share` の特徴の読み出し速度を測る。ジョブの実行中は始めない。
