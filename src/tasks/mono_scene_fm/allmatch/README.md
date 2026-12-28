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
run balls <同じ引数。--match001 と --meiji3 は a1024 の版> --method a1024 --output $V/balls-a1024
run teacher --inputs $A --adopted <teacher-20261228-v1/teacher> --skeletons $V/skeletons --output $V/teacher
run data $V --inputs $A
```

最後の `data` は、映像特徴なしで全視点を読み、試合ごとの時刻数・重みの合計・教師の並べ替えの件数・
train だけから求めた統計を出す。サーバーでは `allmatch-v1/` の下に `skeletons/`・`balls-i935/`・`teacher/` を置く。
`balls-a1024/` は採点の post2 だけが読むので、手元に置く。

- 骨格（[skeletons.py](skeletons.py)）: 001 の枠は、採用版の校正で割り当て直す。E033 が読む 001 の骨格は変わらない。
- 前からある特徴と球（[earlier.py](earlier.py)）: 動画の SHA-256、コマ番号、PTS がすべて同じ視点だけを引き継ぐ。
- 教師（[teacher.py](teacher.py)）: 入力の枠は直さず、教師の側を視点ごとに1つの並びで入力の枠に合わせる。
  正解を見て名前を合わせる処理なので、件数と名前を `manifest.json` の `slots` に残す。評価用の行には、推定で足した球が入らない。
- シングルスで出場していない枠は `player_slots` が偽になり、モデルの注意から外れ、損失と評価の重みも0になる。
  出場していて検出できない枠は `player_slots` が真のままで、関節の有効フラグだけが0になる。

### ダブルスの枠の合わせ方

手前の2人、奥の2人のそれぞれで、教師の関節をそのカメラに投影し、入力の2Dとの距離（px）の中央値が小さい並びを選ぶ。
ただし、もう一方の並びが2倍以上遠い時刻が、比べられる時刻（両方に共通の関節が4つ以上）の 2/3 に満たなければ、
並べ替えずに元の並びのままにする（`undecided`）。シングルスは、1人しかいない選手を入力の枠に移すだけ。

| 視点（001・004・005・006） | ダブルス | 並べ替え | 決めずに元のまま | 1人が2枠に入った側 | 途中で相方を映す時刻 | シングルスで枠を移した視点 |
|---|---:|---:|---:|---:|---:|---:|
| train 272 | 176 | 1（`match_001-clip_066-cam3`） | 3側 | 3側 | 1,408 / 198,366 | 93 |
| 001 の val と 006、計 155 | 44 | 0 | 0 | 0 | 19 / 65,545 | 109 |

決めなかった3側は `match_001-clip_035-cam3`・`clip_065-cam3`・`clip_066-cam2` の奥で、どれも1人が2枠に入っている。
002・003・007 は人物の抽出が終わっていないので、まだ数えていない。**版ができたら、学習を投入する前に**、`slots` の
`undecided`・`one_person_in_both`・`crossed_times` を見る。ダブルスの 002・003 は特に確かめる。

## 学習と評価（E034）

学習は `e034-allmatch-b` の1本だけ。レシピは `e029-vjepa-comb` と同じで、違うのはデータ、更新数（109,000）、checkpoint の間隔
（2,500 更新、結果には影響しない）。設定の検査は、全試合版のほかの設定を受け付けない。

```bash
entry=src/tasks/mono_scene_fm/scripts/meiji/submit_fm.sh
bash "$entry" submit train-group allmatch-v1 1 --feature-placement pinned e034-allmatch-b
bash "$entry" submit evaluate-group allmatch-v1 1 e034-allmatch-b@<run ID>
```

学習は1つのジョブで最後まで行う。制限時間は48時間で、最初の約1時間は特徴 508 GB の照合に使う。

### 学習の前の検査と計時

`train-group` は、特徴を読み終えた後、最初の更新の前に [job.py](job.py) の検査を行う。別のジョブでの計時（`time-group`）はない。

1. 使い捨てのモデルで300更新。初めに、全体・ディスク・RAM・ダブルス・シングルスのそれぞれで最長の例を通す
   （全体の最長は、メモリを余分に使う feedback のある更新とない更新の両方）。残りは本学習の最初の例を同じ順に読み、計時する。
   50更新ごとに、時刻と経過秒を1行出す。
   照合で OS のキャッシュに載ったファイルは、計時の前に外す。
2. 計時した1更新の時間を、全 640 例の平均の長さに直す。更新数を掛け、val の時間を足したものが学習時間の見積り。
3. [再開の検査](../training/recovery.py)。短い学習を止めて続け、止めない学習と比べる。

次のどれかなら、学習を始めずに非0で終わる。更新数を自動で変えることはない。

- 非有限値、メモリ不足、そのほかの例外
- 検査が60分で終わらない（検査のプロセスを止める）
- 再開の検査の失敗
- 見積り × 1.1 が 44 時間を超える。収まる最大の更新数は `check.json` の `timing.updates_within_limit` に出る

検査は学習とは別のプロセスで行い、終わってから学習のプロセスを始める。モデル・optimizer・乱数・例の順は seed から作り直されるので、
検査の有無で学習の結果は変わらない。結果は `check.json`（合否と理由、時間、読み出し・照合・待ち、GPU と RAM の空き）と
`check-updates.jsonl`（1更新1行）に残り、不合格のときも Drive に送る。

### 途中で止まったら

run ID を付けて続ける。検査は省く。

```bash
bash "$entry" submit train-group allmatch-v1 1 --feature-placement pinned e034-allmatch-b@<run ID>
```

- 元と同じコミットの checkout から投入する。コミット・設定・データの版のどれかが違えば、更新の前に止まる。
- 2回目以降の続きには、最後に checkpoint を残した run の ID を使う。最新の2つ（`resume-0`・`resume-1`）と、終わりの `last` が残る。
- サーバーの `checkpoint.json` が指すファイルから続ける。[Drive に送れなかった checkpoint](../training/README.md#教師統計学習と復元) からも続けられる。
- 途中の checkpoint は評価できない。`evaluate-group` は、設定の更新数まで終わったものだけを受け付ける。

### 特徴の置き場所

train の特徴は 508 GB で、ジョブの 256 GB に入らない。[placement.py](placement.py) が、入らない分をローカルディスクに残す。
計画では 6 GB 以上を空けておく（6.4 GB の見込み）。001・004・005 の特徴は `/var/tmp` にあるのでそのまま読み、
足りない分は `/hpc_share` から `/var/tmp/$USER/mono_scene_fm_disk/` へ写す（約 85 GB）。

- 残す例は、大きさだけで決まる。例の順番と値は、どこに置いても変わらない。
- 写しも元のファイルも SHA-256 を全件照合してから使う。空きが 50 GB を割るなら、写す前に止まる。
- 学習中は [disk.py](../training/disk.py) が次の例を先に読み、使う直前にもう一度照合する。読めない・変わったときは例外で止まり、
  `/hpc_share` へは切り替えない。
- `metrics.jsonl` の `disk_*` と、`summary.json` の `disk` に、読み出しの量・速度・待ち時間が出る。`disk_read_thread_seconds` は読み出し、
  `disk_hash_thread_seconds` は SHA-256 の照合だけの時間で、4つの読み手の合計。どちらが待ちの原因かを見分ける。
- 写しは次のジョブが照合して再利用する。E034 の学習と評価が終わったら、研究の担当が続きの予定がないことを確かめて、
  `/var/tmp/$USER/mono_scene_fm_disk/` を中の写し（約 85 GB）と、途中で止まった写しの残りごと消す。

### 評価

`evaluate-group allmatch-v1` は、001 の val 44 視点と、学習に使わない match_006 の 111 視点を生成する。別のディレクトリと別の表に出し、
両方の平均は出さない。学習に使った試合の成績も出さない。006 は 004・005・007 と同じ日・同じ場所・同じカメラで撮ったので、
「未学習の試合」であって「未知の撮影環境」ではない。

採点は、回収したディレクトリを [tables.py](tables.py) に渡して手元の CPU で行う。`weights` は
[post2](../training/README.md#e033-の共通採点) の `nets.pt`。

```bash
run contacts --inputs $A --match001 data/mono_scene_fm/match001-v1/teacher --events <events-v2> \
  --record <match_006b-v1/record> --output $V/contacts.json
run tables --run <run>/e034-allmatch-b --root $V --inputs $A --contacts $V/contacts.json --weights "$weights" --output "$dest"
```

- E033 と同じ post2（重み・係数・a1024）に通し、[E033 の採点](../evaluation/common.py)の関数で、補正前と補正後を並べて出す。
  シングルスの空き枠は、並べ替えにも、手首への球の補正にも使わない。
- 表は、001 の val、006 の全体、006 の前半（23クリップ・69視点）、追加の14クリップ（42視点）の4つ。前半の映像は球の検出器の学習に
  使ったが、追加の14クリップは使っていない。読むときの注意は、結果の `notes` に入る。
- どの値にも95%区間が付く。クリップごとに視点を平均し、クリップを1万回再抽出する（E033 の採点と同じ関数、seed 42）。
- `strata` は球の未検出の長さ・打点とバウンドの前後・手前と奥の内訳、`coverage` は採点した時刻の割合。打点とバウンドは採用版の教師に
  ないので、[contacts.py](contacts.py) が3か所から集める。
- `names` に、教師と予測を並べ替えた視点と、クリップの途中で人が入れ替わった視点の数が出る。
- `failures` は、001 の val と 006 の全体のそれぞれで、post2 後の球・骨盤・MPJPE の誤差が最も大きい3視点。視点ごとに誤差の大きい時刻を
  3つまで、0.5秒以上離して添える（`frame` はその動画のコマ番号、`time` は30 Hz の配列の位置）。

E029 の保存済みの予測は、参考として 001 の val にだけ並べられる。学習も生成もしない。教師と採点の時刻は同じだが、生成と post2 には
E029 が使った旧校正のカメラと骨格（`m001-skeleton-v2`）を使うので、差には校正と教師の違いも入る。

```bash
run tables <同じ引数> --reference <E029 の評価>/e029-vjepa-comb <E029 の評価>/e029-vjepa-comb-43 --data data --skeletons <m001-skeleton-v2>
```
