# ジョブの投入・監視・回収

## 投入

操作は SSH 先の Bash で実行する。投入前に `nvidia-smi` と `bjobs -u all -q gpu` を確認する。
`gpu` キューは `JL/H=1`（1 ホストあたり 1 ジョブスロット）のため、`submit.sh` には
`--cpus 1`、直接 `bsub` する場合は `-n 1` を指定する。複数スロットを要求すると GPU が空いていても開始できない。
対象 commit の `uv.lock` と CUDA 拡張のビルド入力は bootstrap の記録と一致する必要がある。
差がある場合は別の作業ルートに対象 commit の環境を作る。

```bash
export TENNIS_MEIJI_IA_ROOT="/hpc_share/$USER"
remote_scripts=".agents/skills/tennis-meiji-ia/scripts/remote"
commit=$(git rev-parse HEAD)
bash "$remote_scripts/submit.sh" --session "$session" --commit "$commit" \
  --provider codex --issue "$issue" --cpus 1 --mem 64G --gpu-wait 15m \
  --input "$drive_input" --outputs "outputs/$task/$purpose/$experiment" \
  -- bash path/to/workload.sh
```

GPU は既定で `exclusive_process`。同一ジョブ内で複数プロセスが GPU を使う場合は
`--gpu-mode shared` を `--` の前に付ける。どちらも `j_exclusive=yes` で他ジョブとの排他を保ち、
選択したモードを `status.json` の `resources.gpu_mode` に記録する。

`--issue` と `--provider` は training-queue と同じ用途。必要なら `--branch` で commit を指す ref を
明記する。LSF のメモリ申告は既定 64 GiB。
LSF の実メモリ制限は今回のサーバー設定では強制されないため、申告に収める。
run ID は `YYYYMMDDTHHMMSSZ-<4桁hex>`。投入時の JSON に LSF ID と運用記録先が返る。
`runs/<run-id>/checkout` に detached worktree と submodule を置き、コマンドをそのディレクトリで起動する。
worktree 名を `checkout` にすることで、プロジェクト相対の `src/…` を設定から解決できる。
共有 venv を利用し、run のソースを `PYTHONPATH` の先頭へ置く。通常の `python` と
`python -m` を使い、`cd` した場合もこの環境変数を引き継ぐ。

`--input` は、Drive root 相対の `data/…` または `ckpt/…` にある検証対象ディレクトリ。
複数ある場合はフラグを繰り返す。commit 内の
[tennis-drive の manifest pins](../../tennis-drive/references/commands.md#閉じたdirectoryの一括取得照合) を使って
sidecar とファイル集合を照合し、ローカル XFS の `/tmp/$USER/<run-id>/inputs` に取得する。
ジョブは `$TENNIS_MEIJI_IA_INPUT_DIR/<Drive root 相対パス>` で参照する。
照合が完了すると `status.json` の `inputs` に `download-tree` の結果（`status`、`verified`、`reused`、
件数、バイト数、期待 manifest の SHA-256）と `elapsed_seconds` が入り、`job.log` に入力ごとの開始・完了時刻が残る。
`elapsed_seconds` には manifest の取得、ファイル転送、照合を含む。
細かいファイルが多い入力はアーカイブとして取得し、ジョブ内の一時ディレクトリへ展開する。
終了処理で run 固有の一時ディレクトリを消す。

## GPU の開始前判定

`env.sh --job` で環境物を照合し、Drive への書き込みと入力の取得・照合を済ませる。
GPU の空きは CUDA 初期化の前と、コマンド起動の直前に確かめる。
最初の判定が通ったら `torch.cuda.is_available()` と GPU 名を検査する。
GPU 判定は約 1 秒間隔の 3 サンプルを取り、他の UID の計算プロセス、2 GiB を超える使用メモリ、
3 サンプルすべてで 10% を超える使用率のいずれかで使用中とする。使用中なら 60 秒ごとに再確認する。
`--gpu-wait`（既定 15 分）は入力取得後から両方の判定に使う上限で、再採取の時間も含む。
期限内に空きが確認できなければ `gpu_busy`、終了値 75。`0s` では各箇所で一度ずつ判定する。
UID を確認できない計算プロセスも使用中として扱う。
必要な再投入は利用者が判断する。実行中に他のプロセスを検知したら警告を記録し、
他の利用者の処理にはシグナルを送らない。

## 出力の永続化

`--outputs outputs/<task>/<purpose>/<experiment>` を指定すると、Drive の下に run ID を付ける。
ジョブに `TENNIS_MEIJI_IA_OUTPUT_DIR`（run 固有のローカル出力ディレクトリ）、
`TENNIS_MEIJI_IA_DRIVE_OUTPUTS`（rclone URI）、`TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT`
（`gdrive:` を除いたパス）、`RCLONE_CONFIG` が渡る。成果物があるジョブはこの出力ツリーを使う。

学習では [共通 training runner の ArtifactStore](../../tennis-colab/references/commands.md) の
`run.artifact_store.mode=rclone`、`remote=gdrive`、`remote_root=$TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT`
と周期同期を設定する。設定の `paths.output_root` は `"${TENNIS_MEIJI_IA_OUTPUT_DIR%/*}"`、
`run.output_dir` は `"${TENNIS_MEIJI_IA_OUTPUT_DIR##*/}"` にする。
取得した入力は `paths.data_root="$TENNIS_MEIJI_IA_INPUT_DIR/data"` と
`paths.checkpoint_root="$TENNIS_MEIJI_IA_INPUT_DIR/ckpt"` から相対パスで指定できる。
checkpoint は保存のたびに runner が Drive へ送る。ArtifactStore の保存エラーが伝播したら、
ジョブはその時点で `command_failed` で終わる。`stderr.log` に出る `ArtifactStoreError`
を確認する。コマンドで `2>&1` を使う場合は `stdout.log` に記録される。
推論などの任意の処理では、成果物を書くコマンドを `run_with_outputs.sh` で実行する。
コマンドが成功すると、最後に作った集約ファイルも含めて出力ツリー全体を転送する。

```bash
bash .agents/skills/tennis-meiji-ia/scripts/remote/run_with_outputs.sh \
  bash path/to/workload.sh
```

コマンドが成功したら、宣言された出力ツリーを Drive と照合し、運用記録を保存してから
`completed` に進む。診断など運用記録だけで完結するコマンドでは `--outputs` を省略できる。

## 監視・回収・後片付け

```bash
# WSL
.venv/bin/python scripts/meiji_ia.py status --via auto --run-id "$run_id"
.venv/bin/python scripts/meiji_ia.py status --via drive --run-id "$run_id"
```

`auto` は SSH に接続できないとき Drive を読む。`--run-id` を指定すると stdout、stderr と
ジョブログの末尾も返る。LSF の状態は SSH 経路で確認する。運用記録は
`operations/meiji-ia/<session>/<run-id>/`、サーバーでは `runs/<run-id>/record/`。
run の状態、heartbeat、GPU の CSV（使用率、メモリ、電力、計算 PID）、コマンド、ログを
実行中から 60 秒ごとに保存する。ラッパーが行う運用記録の周期保存・正常終了時の保存と
`--outputs` の最終照合には、最初の失敗から 10 分間の再試行を適用する。
期限に達した試行にも通常の I/O タイムアウトを与える。
その結果も失敗なら `failed` と `drive_save_failed` を記録し、実行中のコマンドを止める。
投入時とジョブ内の運用記録は `rclone copy --checksum --no-traverse` で送る。
少数ファイルを名前とチェックサムで照合し、転送先全体の走査を省く。

`status.json` は `schema_version: 1`。主な項目は以下。

- `run_id`、`session`、`provider`、`issue`、`lsf_job_id`、`resume_of`
- `git`（commit、branch、`uv_lock_sha256`）、`command`、`resources`、`inputs`
- `state`、`history`、`heartbeat_at`、`reason`、`warnings`、`ended_at`、`exit_code`
- `gpu`（開始前判定、デバイス、外部プロセスの検知回数、ピーク MiB）
- `drive_record`、`record_synced_at`、`outputs`（Drive 相対パスと最後に照合した時刻）

通常は `submitted → preflight → running → finalizing → completed`。
開始前の失敗や停止は `running` を経ず、`finalizing` の後に `failed`、`gpu_busy`、
`cancelled` のいずれかに進む。実行前後の異常は `reason` を読む。
非終端の heartbeat が 10 分以上古いとき、CLI の表示状態を `unknown` とする。
元の状態は `recorded_state` に残る。

`bkill <LSF ID>` は RUN 中に INT、続いて TERM を送る。終端の `status.json` を送る直前の
取消確認までに届いた最初の信号を反映し、転送に時間のかかるログは末尾を `*.tail.log` に保存する。
その確認からアップロード完了までに信号が届き、送信が成功した場合、Drive が受理した状態をローカルにも確定し、
信号をサーバー側の `job.log` に記録する。アップロードが失敗した場合は、受け取った信号を使って
`cancelled` の保存を試みる。この順序で Drive に公開した終端 JSON とローカル記録を一致させる。
成果物は実行中に逐次送っておく。
PEND 中の取消や SIGKILL ではジョブ内の終了処理が動かないため、LSF の状態と heartbeat を照合する。
Drive の保存状態に応じた復旧は [復旧手順](recovery.md) を参照する。

必要な成果物は [tennis-drive](../../tennis-drive/SKILL.md) で照合して回収する。
終端の `status.json` が Drive と一致したら、SSH 上で `bash "$remote_scripts/cleanup.sh" "$run_id"`
を実行する。削除対象は run の detached worktree。旧配置の `runs/<run-id>/src` も扱う。
サーバー側の保存が確認できなければ
ログや checkpoint を先に回収する。
