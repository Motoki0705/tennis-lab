# 操作の詳細

日常の操作は [SKILL.md](../SKILL.md#よく使う操作) にある。引数の一覧は `colab.py <コマンド> --help` で確かめる。

## 初回の準備

```bash
.agents/skills/tennis-colab/scripts/colab.py install
.agents/skills/tennis-colab/scripts/colab.py login
.agents/skills/tennis-colab/scripts/colab.py doctor
```

- `install` は、このスキルで動作を確かめた版の公式CLIを、専用の場所へ入れる。LinuxとWSLで使える。
- `login` は、利用者が自分の端末で実行する（Claude Codeなら先頭に `!` を付けて入力してもらう）。
  表示されたURLをブラウザで開いて同意し、出てきたコードを端末へ貼る。URLやコードを会話へ貼らせない。
- Driveの認証は [tennis-drive](../../tennis-drive/references/authentication.md) と共通で、設定を選ぶ順序とオプション名も[同じ](../../tennis-drive/references/commands.md#接続設定)。

## GPUを確保できないとき

GPUが割り当てられないと、`start` は1、2分で終了コード4になる。何も確保されず、同じ名前をまた使える。
空くまで待つときは、`--wait` に上限の秒数を付ける。5分おきに頼み直す。

確保できた時点から課金が始まる。いつ確保されてもよいかを、先に利用者へ確かめる。
誰も見ていない間に課金が続かないように、実行と解放までつないで、1つのバックグラウンド処理にする。

```bash
.agents/skills/tennis-colab/scripts/colab.py start court-work --ref HEAD --wait 10800 && {
  .agents/skills/tennis-colab/scripts/colab.py exec court-work --job evaluate --persist outputs/task/evaluate/run-id --wait --script evaluate.sh
  .agents/skills/tennis-colab/scripts/colab.py stop court-work
}
```

`evaluate.sh` には、`uv sync --locked` から始まる手順を書く。ジョブが失敗しても、記録をDriveに残して解放する。

CLIからは確保できないのに、ブラウザからはつながることがある。待てないときは、利用者にブラウザのノートブックで
同じ種類のGPUへ接続してもらい、そのVMを引き継ぐ。VMの名前は `doctor` に出る。`stop` すると、ブラウザ側の接続も切れる。

```bash
.agents/skills/tennis-colab/scripts/colab.py start court-work --vm gpu-l4-example
```

利用規約への同意が済んでいないときも、空きがないときと同じ応答になる。アカウントやプランが新しければ、
利用者にブラウザで <https://colab.research.google.com/> を開いて同意してもらう。

## 学習

環境と入力を用意してから、学習を始める。入力の置き場所と必要なsubmoduleは、各taskのREADMEで確かめる。

```bash
.agents/skills/tennis-colab/scripts/colab.py exec court-work --job prepare --wait --script - <<'EOF'
uv sync --locked
git submodule update --init --depth 1 third_party/dinov3
.agents/skills/tennis-drive/scripts/drive.py download data/example-v1 data/example-v1
.agents/skills/tennis-drive/scripts/drive.py download ckpt/example/best.ckpt ckpt/example/best.ckpt
EOF

.agents/skills/tennis-colab/scripts/colab.py exec court-work --job court-train \
  --runner-output outputs/court_detection/train/example/s42 -- \
  .venv/bin/python -m src.tasks.court_detection.scripts.train \
  'data.source.scene_ids=[B00,B01,B02,B03]' \
  run.output_dir=court_detection/train/example/s42 \
  training.checkpoint.save_top_k=-1 \
  run.artifact_store.mode=google_drive \
  run.artifact_store.remote=gdrive \
  run.artifact_store.remote_root=tennis_lab/outputs/court_detection/train/example/s42 \
  run.artifact_store.sync_interval_seconds=60
```

- `run.artifact_store` を設定すると、学習runnerがcheckpointを保存するたびにDriveへ送る。
  `--runner-output` には同じ出力フォルダを書く。workerは学習中そこへ触らず、終了後に残りを保存する。
- `remote_root` は `tennis_lab/` を付けて書く。Driveの認証設定は `RCLONE_CONFIG` で渡るので、指定は要らない。
- 入力の取得と学習の保存は、`start` で選んだcommitのコードが行う。`mode=google_drive` のない古いcommitは
  `rclone` を使うので、mainを取り込んでから `start` する。
- runnerを使わない学習では `--persist` を使い、checkpointは一時名で書き終えてから改名する。
- 再開するときは、checkpoint・設定・出力先を明示する。条件を変えるなら新しいrunにする。

## ファイルとコード

```bash
.agents/skills/tennis-colab/scripts/colab.py upload court-work ./settings.yaml tmp/settings.yaml
.agents/skills/tennis-colab/scripts/colab.py download court-work outputs/task/summary.json ./summary.json
.agents/skills/tennis-colab/scripts/colab.py diff court-work ./court-work-changes
```

- VM側の相対pathはcheckout（`/content/tennis-lab`）から数える。1ファイル16MiBまで。大きなものはDriveを使う。
- `diff` は、変更を `changes.patch`、新しいファイルを `untracked/` に書き出す。変更がなければフォルダを作らない。
  手元の対象worktreeとcommitを照合してから適用し、確認してcommitする。
- 取り出したあとに新しいcommitへ進むときは、VMの変更を消してから `setup --ref` を実行する。

```bash
.agents/skills/tennis-colab/scripts/colab.py exec court-work --wait -- git reset --hard
.agents/skills/tennis-colab/scripts/colab.py setup court-work --ref HEAD
```

`setup --ref` は、VMのcheckoutに変更が残っているときと、ジョブが動いているときは何もせず失敗する。
依存パッケージやsubmoduleの版が変わったときは、続けて `uv sync --locked` や `git submodule update` をジョブで実行する。

## 中止と保存

```bash
.agents/skills/tennis-colab/scripts/colab.py cancel court-work court-train
.agents/skills/tennis-colab/scripts/colab.py save court-work court-train
.agents/skills/tennis-colab/scripts/colab.py recover court-work court-train
.agents/skills/tennis-colab/scripts/colab.py stop court-work --discard
```

- `cancel` は、ジョブが起動したプロセスをすべて止め、そこまでの成果物を保存して終わるのを待つ。
  終了の合図から30秒は、書きかけのものを書き終える時間として待つ。
- `save` は、終わったのに保存できなかったジョブ（`save_failed`）を、原因を直したあとで保存し直す。
- `recover` は、workerが消えたジョブ（`unknown`）を片付ける。拒否される条件は[障害からの再開](runtime.md#障害からの再開)に書く。
- `stop --discard` は、確認も保存もせずに解放する。VMにしかないものは失われる。
  不要と分かっている動作確認の出力だけの場合を除き、利用者に確かめてから使う。
