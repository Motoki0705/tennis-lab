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

球と人物の抽出は、2D検出を入力に使う学習のための入口で、E034 では使わない。

## 教師の版

E034 のモデルが読むのは映像と、シングルスかダブルスかだけ。選手と球の 2D 検出は、入力にも、教師の並びを決めるのにも使わない。
版は教師だけで、映像特徴を待たずに手元で作れる。全 795 視点を求め、1つでも欠けていれば出力を残さずに止まる。
`--only video_000 match_001-clip_066` を付けると、その記録・クリップだけの版になる（見るためのもので、学習は始まらない）。

```bash
export OMP_NUM_THREADS=1 PYTHONPATH=.
A=outputs/mono_scene_fm/allmatch/allmatch-fm-v1/inputs V=outputs/mono_scene_fm/allmatch/<版の名前>
run() { .venv/bin/python -m "src.tasks.mono_scene_fm.allmatch.$@"; }
run teacher --inputs $A --adopted <teacher-20261228-v1/teacher> --output $V/teacher
run data $V --inputs $A
```

`data` は、映像特徴なしで全視点を読み、試合ごとの時刻数・重みの合計・下の並びの件数・train だけから求めた統計を出す。
サーバーでは `allmatch-v1/teacher/` に置く。

- 評価用の行には、推定で足した球が入らない。
- カメラの K/R/t は、投影の損失と、画素の誤差の採点だけに使う。checkpoint の `dataset.model_inputs` に、使う・使わないを残す。
- 前からある特徴（[earlier.py](earlier.py)）: 動画の SHA-256、コマ番号、PTS がすべて同じ視点だけを引き継ぐ。

### 選手の枠

モデルは4人を枠 0〜3 に分けて出す。どの枠が誰かは、教師の3D位置とカメラのある側だけで決める。E005 が学習した match_001 の
教師と同じ決まり（[slot_order](../generate_dataset/players.py)）で、クリップの間は変えない。

1. カメラのある側を手前とする座標で、手前の2人が枠 0・1、奥の2人が枠 2・3。
2. 組の中では、2人とも姿勢がある最初の時刻に、コートの左（x が小さい）にいた人が先。途中で左右が入れ替わっても、枠は人に付いていく。
3. シングルスは、手前が枠 0、奥が枠 2。枠 1・3 は空きで、モデルの注意から外れ、損失と評価の重みも0になる。

採用版の教師は、初めからこの並びになっている。[teacher.py](teacher.py) は並べ替えず、全視点で決まりを計算し直して、1視点でも違えば止まる。
同じクリップの視点どうしで、枠と人の対応が合うこと（ネットの反対側のカメラでは逆順）も確かめる。

| ダブルス、側ごと | 学習（001〜003） | 001 の val |
|---|---:|---:|
| 側の数 | 944 | 88 |
| 並びを決める時刻の、2人の左右の差の最小 | 1.66 m | 3.14 m |
| クリップの途中で左右が入れ替わっている時刻 | 25,825 / 271,374（9.5%） | 1,200 / 35,075（3.4%） |
| そのような時刻が 25% を超える側 | 129 | 4 |
| 50% を超える側 | 24 | 0 |

- 件数は `manifest.json` の `slots` と、視点ごとの `sides` に残る。25% を超える側も除かない。
- 損失は枠を固定して計算するので、並びに敏感（標準化の統計も枠ごと）。採点は、側ごとにクリップで1つの並びを選ぶので敏感でない。
- 左右の入れ替わりに、3D追跡の取り違えが混ざっているかは確かめていない。

## 学習と評価（E034）

学習は `e034-allmatch-video` の1本だけ。[E005](../../../../knowledge/research/4891-qwen4-fm/experiments/E005.md) の `e005-vjepa-fm` と
違うのは、データと教師、FK の損失（`fk_weight` 40）、更新数（50,000）、checkpoint の間隔（2,500 更新、結果には影響しない）。
更新数は、`/hpc_share` を読む速さだけで決めた（1例あたり約78回。E005 は約170回）。設定の検査は、全試合版のほかの設定を受け付けない。

```bash
entry=src/tasks/mono_scene_fm/scripts/meiji/submit_fm.sh
bash "$entry" submit train-group allmatch-v1 1 --feature-placement pinned e034-allmatch-video
bash "$entry" submit evaluate-group allmatch-v1 1 e034-allmatch-video@<run ID>
```

学習は1つのジョブで最後まで行う。制限時間は48時間で、最初に特徴 280 GB を GPU と RAM に読み込む（150 MB/s で約31分、100 MB/s で約47分）。

### 学習の前の検査と計時

`train-group` は、特徴を読み終えた後、最初の更新の前に [job.py](job.py) の検査を行う。別のジョブでの計時（`time-group`）はない。

1. 使い捨てのモデルで300更新。初めに、全体・GPU・RAM・`/hpc_share`・ダブルス・シングルスのそれぞれで最長の例を通す
   （2回ずつ。1回目は optimizer の状態がまだメモリにない）。残りは本学習の最初の例を同じ順に読み、計時する。
   50更新ごとに、時刻と経過秒を1行出す。読んだファイルはジョブのホストのキャッシュに残さないので、読み出しも計時に入る。
   NFS サーバーのキャッシュは外せず、計時が速めに出ることはある。
2. 計時した1更新の時間を、全 640 例の平均に直す。長さで直した値と、`/hpc_share` から読む量で直した値の大きいほうを使う
   （読み出しを待つ間は、時間が量で決まる。最初の約300更新は量が平均より6%少ない）。更新数を掛け、val の時間を足したものが学習時間の見積り。
3. [再開の検査](../training/recovery.py)。短い学習を止めて続け、止めない学習と比べる。使う8視点は、時刻数と教師の
   欠けだけで決める（最長、最短、ダブルスの最長2、シングルスの最長、球の教師が少ない2、姿勢の教師が少ない1）。

次のどれかなら、学習を始めずに非0で終わる。更新数を自動で変えることはない。

- 非有限値、メモリ不足、そのほかの例外
- 検査が60分で終わらない（検査のプロセスを止める）
- 再開の検査の失敗
- 見積り × 1.1 が 44 時間を超える。読み込みと検査が長引いてジョブの残りが 44.5 時間を切ったら、上限は残り − 0.5 時間に下がる。
  使った上限は `check.json` の `limit_hours`、収まる最大の更新数は `timing.updates_within_limit` に出る。この時は再開の検査を省いてすぐ終わる

検査の60分に、280 GB の読み込みは入らない（検査の前に終わる）。検査が読むのは約 150 GB で、150 MB/s なら約16分。
約 40 MB/s より遅いと、見積りが出る前に60分で切れる。

検査は学習とは別のプロセスで行い、終わってから学習のプロセスを始める。モデル・optimizer・乱数・例の順は seed から作り直されるので、
検査の有無で学習の結果は変わらない。結果は `check.json`（合否と理由、時間、読み出し・照合・待ち、GPU と RAM の空き）と
`check-updates.jsonl`（1更新1行）に残り、不合格のときも Drive に送る。

学習が始まった後は、500更新ごとに直近4,000更新の速さで残り時間を出し直す（`metrics.jsonl` の `outlook`）。ジョブに収まらない見込みなら
`fits` が false になり、stderr にも出る。更新数は変えず、学習も止めない。

### 途中で止まったら

run ID を付けて続ける。検査は省く。

```bash
bash "$entry" submit train-group allmatch-v1 1 --feature-placement pinned e034-allmatch-video@<run ID>
```

- 元と同じコミットの checkout から投入する。コミット・設定・データの版のどれかが違えば、更新の前に止まる。
- 2回目以降の続きには、最後に checkpoint を残した run の ID を使う。最新の2つ（`resume-0`・`resume-1`）と、終わりの `last` が残る。
- サーバーの `checkpoint.json` が指すファイルから続ける。[Drive に送れなかった checkpoint](../training/README.md#教師統計学習と復元) からも続けられる。
- 途中の checkpoint は評価できない。`evaluate-group` は、設定の更新数まで終わったものだけを受け付ける。

### 特徴の置き場所

特徴はすべて `/hpc_share` から読み、ほかのディスクには写さない。`/tmp` と `/var/tmp` は使わない。train の 508 GB はジョブの 256 GB に
入らないので、[placement.py](placement.py) が大きい順に置き場所を決める。計画では RAM を 6 GB 以上空けておく。

| 置き場所 | 例 | 量 | 読む回数 |
|---|---:|---:|---|
| GPU | 20 | 47 GB | 学習の前に1回 |
| RAM | 187 | 233 GB | 学習の前に1回 |
| `/hpc_share` に残す（400時刻以下） | 433 | 228 GB | 使うたび。更新の68% |

- 置き場所は大きさだけで決まる。例の順番と値は、どこに置いても変わらない。
- 学習で読むのは約 18.3 TB。150 MB/s なら約34時間で、学習が 40 時間（44 ÷ 1.1）に収まるには平均で約 127 MB/s が要る。
- **照合**: [disk.py](../training/disk.py) は、読むたびにファイル全体の SHA-256 を確かめ、合うまで更新に使わない。学習の前に全件で確かめるのは、
  ファイルの大きさとヘッダーだけ。残した例の中身の違いは、その例を初めて使う前に見つかる（遅くても640更新目）。更新時刻は比べない。
- **速さの上限**: 読み込み・検査・学習・評価のどれも、合計 150 MB/s。サーバーの全員が使う回線の約半分。
  名前の前に `--read-limit 130` のように付けると変えられる。
- **読み方**: 1本の読み出しは、ほとんどの時間を応答待ちに使う。ファイルを 8 MiB ずつに分け、同時に16本で読む。SHA-256 はファイルの順に計算する。
- **読み直し**: NFS の一時的な失敗（EIO・ESTALE・ETIMEDOUT）だけ、同じファイルを5・30・120秒おいて3回まで読み直す。
  ファイルがない・短い・SHA-256 が合わない時は、読み直さずに、ファイル名を出して止まる。
- **記録**: `metrics.jsonl` の `disk_*` と `summary.json` の `disk`。`disk_read_thread_seconds` は読み出し、`disk_held_thread_seconds` は上限での待ち
  （どちらも16本の読み手の合計）、`disk_hash_seconds` は照合の時間。どれが待ちの原因かを見分ける。読み直しの回数は `disk_repeated_reads`。

### 共有ディスクが応えない時

`/hpc_share` は、サーバーが止まると読み出しがいつまでも返らず、待っているプロセスは強制終了も効かないことがある。Python は残った子を待つので、
そのままではジョブが制限時間まで GPU を持ち続ける。[ending.py](../training/ending.py) が、記録を残してから終了コード1で終わらせる。

- 30分のあいだ1つも読み出しが終わらなければ、`stuck.json` を書き、Drive に送り、残った子を待たずに終わる。学習の前から最後まで見張る。
  Drive への送信中は数えない（1回の送信には別に80分の制限がある）。
- 検査の子が60分で終わらず、強制終了も効かない時も、`check.json` と `summary.json` を送った後に終わる。記録に使うのは5分まで。
- 学習の途中なら、最後の checkpoint から[続けられる](#途中で止まったら)。
- ジョブのランナーの記録も `/hpc_share` にあるので、共有ディスク全体が止まっている間は、戻るまで終わらないことがある。

### 評価

`evaluate-group allmatch-v1` は、001 の val 44 視点と、学習に使わない match_006 の 111 視点を生成する。別のディレクトリと別の表に出し、
両方の平均は出さない。学習に使った試合の成績も出さない。006 は 004・005・007 と同じ日・同じ場所・同じカメラで撮ったので、
「未学習の試合」であって「未知の撮影環境」ではない。

採点は、回収したディレクトリを [tables.py](tables.py) に渡して手元の CPU で行う。

```bash
run contacts --inputs $A --match001 data/mono_scene_fm/match001-v1/teacher --events <events-v2> \
  --record <match_006b-v1/record> --output $V/contacts.json
run tables --run <run>/e034-allmatch-video --root $V --inputs $A --contacts $V/contacts.json --output "$dest"
```

- 予測は補正せずに採点する。post2 は 2D 検出を使うので通さない。計算は [E033 の採点](../evaluation/common.py)と同じ関数。
- 表は、001 の val、006 の全体、006 の前半（23クリップ・69視点）、追加の14クリップ（42視点）の4つ。読むときの注意は、結果の `notes` に入る。
- どの値にも95%区間が付く。クリップごとに視点を平均し、クリップを1万回再抽出する（E033 の採点と同じ関数、seed 42）。
- `strata` は打点とバウンドの前後・手前と奥の内訳、`coverage` は採点した時刻の割合。打点とバウンドは採用版の教師に
  ないので、[contacts.py](contacts.py) が3か所から集める。
- `names` は、ダブルスで予測の並びを替えて採点した側の数（`sides_reordered`、手前と奥の別は `reordered`）と、教師に近い並びが
  クリップの途中で替わった回数（`changes_inside`、2人分で数える）。ダブルスがあるのは 001 の val だけ。
- `failures` は、001 の val と 006 の全体のそれぞれで、球・骨盤・MPJPE の誤差が最も大きい3視点。視点ごとに誤差の大きい時刻を
  3つまで、0.5秒以上離して添える（`frame` はその動画のコマ番号、`time` は30 Hz の配列の位置）。

E005 と E029 の保存済みの予測は、参考として 001 の val にだけ並べられる。学習も生成もしない。教師と採点の時刻は同じだが、どちらも
match_001 だけを旧教師と旧校正で学習したので、差には教師と校正の違いも入る。E029 には [post2](../training/README.md#e033-の共通採点) の
補正後も並べる。post2 には、E029 が使った旧校正のカメラと骨格（`m001-skeleton-v2`）、a1024 の球（`m001-ball-a1024dp-v1`）、重み `nets.pt` を渡す。

```bash
run tables <同じ引数> --reference <E005 の評価>/e005-vjepa-fm <E029 の評価>/e029-vjepa-comb --data data \
  --skeletons <m001-skeleton-v2> --balls <m001-ball-a1024dp-v1> --weights "$weights"
```
