# ジョブの約束

操作は [SKILL.md](../SKILL.md) のコマンドで行う。ここでは、投入した後に何が起き、ジョブが何を守ればよいかを示す。

## 投入

`submit` は手元の投入スクリプトを SSH で送り、サーバー上で次の順に処理する。

1. commit を GitHub から取得し、[環境の入力](environment.md#構築と再構築)が作業ルートの環境と同じことを確かめる。
2. 入力を取得した後もシステムディスクに 50 GB 以上の空きが残ることを確かめる。足りなければ `disk_low` で断る。
   順番待ちの間に減ることもあるので、ジョブの開始時にも確かめる。
3. `runs/<run_id>/checkout` に worktree と submodule を作る（約30秒）。
4. ジョブの監視役を LSF に投入し、最初の記録を Drive に保存する。

run ID は WSL 側で決めて送る。返事の前に接続が切れると、つながり次第、同じ run ID で成否を確かめる。
30分たっても確かめられなければ `submission_unconfirmed` を返す。再投入せずに `status <run_id>` で調べる。

`--mem` の既定は gpu キューで 64 GiB、cpu キューで 8 GiB。申告を超えても LSF は止めないので、申告に収める。
LSF は、`--mem` の全部をジョブの終わりまで予約する。共有メモリ（memfd など）をこのジョブの使用と数えないので、大きな共有メモリを
置くジョブは空きを二重に減らし、ほかの人のジョブが始まらなくなる。置き終わる時刻が分かるなら `--mem-later 40G@90m` を付ける。
予約は 90 分後から 40 GiB になる。ジョブは、その時刻より前にメモリを確保し終えたことを自分で確かめる。
gpu キューで開始できるのは1スロットのジョブだけなので、`--cpus` は既定の 1 のままにする。

サーバーの shell から投入するときは `submit.sh` を使う。引数は `submit` と同じで、`--commit` を省略できない。
作業ルートは `TENNIS_MEIJI_IA_ROOT` に絶対パスで指定する。

## ジョブに渡る環境

作業ディレクトリは投入した commit の worktree。`python` は作業ルートの共有 venv で、`cd` した後も
その worktree の `src` を読み込む。

| 環境変数 | 内容 |
|---|---|
| `TENNIS_MEIJI_IA_OUTPUT_DIR` | 成果物を書くディレクトリ。サーバーでは `runs/<run_id>/result-files` |
| `TENNIS_MEIJI_IA_INPUT_DIR` | `--input` の取得先。この下に Drive と同じ相対パスで置かれる |
| `TENNIS_MEIJI_IA_DRIVE_OUTPUTS` | Drive の保存先の rclone URI。`--outputs` を指定したときに渡る |
| `TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT` | 上の URI から `gdrive:` を除いたパス |
| `TENNIS_MEIJI_IA_ROOT`、`TENNIS_MEIJI_IA_RUN_ID` | 作業ルートの絶対パスと run ID |
| `RCLONE_CONFIG`、`TMPDIR` | サーバーの Drive 設定と、run 専用の一時ディレクトリ |

一時ディレクトリはシステムディスクの `/tmp/$USER/<run_id>` にあり、終了時に消える。小さい一時ファイルだけに使う。
大きな一時ファイルは `$TENNIS_MEIJI_IA_OUTPUT_DIR` の隣（`runs/<run_id>/` の下）に作り、終わったら消す。

## 入力

`--input` には、Drive root からの相対パスで `data/…` か `ckpt/…` のディレクトリを指定する。複数あれば繰り返す。
実行する commit の [manifest pins](../../tennis-drive/references/commands.md#閉じたdirectoryの一括取得照合) に
載っているものだけを使え、取得後に件数、サイズ、SHA-256 を照合する。結果と所要時間は記録の `inputs` に入る。

**`--input` の取得先は、いまは一時ディレクトリ（`/tmp`）の中にある。**[データを `/tmp` に置かない決まり](../SKILL.md#守ること)があるので、
`--input` は小さい入力だけに使う。大きな入力は先に `/hpc_share/$USER/data` に置いて照合し、ジョブには絶対パスで渡す。
細かいファイルが多い入力はアーカイブにしておき、`/hpc_share` の上で展開する。

## 成果物

`--outputs outputs/<task>/<purpose>/<experiment>` を指定すると、コマンドの成功後に出力ディレクトリ全体を
Drive の `<--outputs>/<run_id>/` へ送り、照合できたときだけ `completed` になる。ファイルが1つもなければ
`outputs_missing` で失敗する。記録だけで足りる診断では `--outputs` を省略できる。

- コマンドが失敗した run の成果物は送らない。`fetch` で取得する。
- 長い処理では、途中の checkpoint を `TENNIS_MEIJI_IA_DRIVE_OUTPUTS` へ自分で送る。サーバーの停止に備えるため。
- [共通 training runner](../../tennis-colab/references/commands.md#学習) を使う学習では、`run.artifact_store.mode=rclone`、
  `remote=gdrive`、`remote_root=$TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT` と周期同期を設定する。
  `paths.output_root` は `"${TENNIS_MEIJI_IA_OUTPUT_DIR%/*}"`、`run.output_dir` は `"${TENNIS_MEIJI_IA_OUTPUT_DIR##*/}"`、
  入力は `paths.data_root="$TENNIS_MEIJI_IA_INPUT_DIR/data"` と `paths.checkpoint_root="$TENNIS_MEIJI_IA_INPUT_DIR/ckpt"` にする。

## GPU の開始前判定

LSF を通さない利用もあり得るため、gpu キューのジョブは CUDA の初期化前とコマンドの直前に空きを確かめる。
約1秒間隔で3回調べ、次のどれかなら使用中とみなす。

- 他の利用者、または所有者を確認できない計算プロセスがある
- 使用メモリが 2 GiB を超える
- 使用率が3回とも 10% を超える

使用中なら60秒ごとに調べ直し、`--gpu-wait`（既定15分）の間に空かなければ `gpu_busy`、終了コード 75 で終わる。
`0s` では待たない。自動では投入し直さない。実行中に他のプロセスを見つけたときは、記録の `warnings` に残して続ける。

## 状態と記録

`status` の `state` は、記録と LSF の状態を合わせたもの。

| state | 意味 |
|---|---|
| `pending` | LSF の開始待ち |
| `preflight` → `running` → `finalizing` | 環境、入力、GPU の確認 → コマンドの実行と成果物の送信 → 最後の照合と保存 |
| `completed`、`failed`、`gpu_busy`、`cancelled` | 終わった run。理由は `reason` にある |
| `lost` | 記録は途中のままで、LSF のジョブは終わっている |
| `unknown` | SSH に届かず、Drive の記録も10分以上更新されていない |

共有ストレージが混んでいると、`preflight` に数分かかる。環境を10分以内に読めなければ `environment_timeout` で終わる。

運用記録は Drive の `operations/meiji-ia/<session>/<run_id>/` とサーバーの `runs/<run_id>/record/` にあり、
実行中は60秒ごとに更新される。中身は `status.json`、`command.sh`、`stdout.log`、`stderr.log`、`job.log` と、
GPU の使用率、メモリ、電力の `gpu.csv`。`status.json`（`schema_version: 1`）の主な項目は次のとおり。

- `run_id`、`session`、`provider`、`issue`、`lsf_job_id`、`resume_of`、`after`
- `git`（commit、branch、`uv_lock_sha256`）、`command`、`resources`、`inputs`
- `state`、`history`、`heartbeat_at`、`reason`、`warnings`、`ended_at`、`exit_code`
- `gpu`（開始前判定、デバイス、他のプロセスの検知回数、ピーク MiB）
- `drive_record`、`record_synced_at`、`outputs`（Drive の相対パスと最後に照合した時刻）

Drive への保存に失敗すると10分間は試し直し、それでも保存できなければコマンドを止めて `drive_save_failed` にする。
`usage` は `preflight` から終了までを数える。LSF の実行時間より1件あたり20秒ほど短い。

`cancel` では、実行中のコマンドに INT、続いて TERM が送られる。約18秒で強制終了になるため、
大きなログは末尾だけを `*.tail.log` に保存する。`--wall-minutes` の上限に達したときは、コマンドを止めて
ログをすべて保存する。どちらも成果物は送らない。

## 終わった後の片付け

ジョブのプロセスがすべて終わると、LSF がサーバー側の片付けを始める。GPU の枠を返した後に動くので、
次のジョブを待たせない。ふつうは2分以内に終わり、共有ストレージが混んでいると10分以上かかる。

1. 監視役が強制終了されていたら、途中の記録を閉じて Drive に保存する。`bkill` なら `cancelled`、それ以外は
   `failed`（`job_lost`）になる。
2. 一時ディレクトリが残っていれば消す。
3. 最後の記録が Drive にあり、worktree に未保存のファイルがなければ、worktree を消す。run の commit にないファイルと、
   投入後に変わったファイルを未保存とみなす。`__pycache__` は数えない。

worktree が残ったときは、`status <run_id>` の `worktree_kept` に理由と次の操作が出る。
開始前に取り消した run は、`cancel` が同じ片付けを始める。`record/` と `result-files/` は消さない。
