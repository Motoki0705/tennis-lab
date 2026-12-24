---
name: tennis-colab
description: Run tennis-lab training, evaluation, and debugging on Google Colab GPUs through one CLI. Use for allocating and releasing an L4 VM, running commands or scripts on a pushed commit, following long jobs and their logs, fixing code on the VM, and resuming after failures, with results saved to Google Drive.
---

# Tennis Lab Colab

> **2026-12-24現在、Colabでは処理を続けられない。** 保存に使う `rclone` がVMで転送を始めると、十数秒以内に
> ColabがVMの割り当てを取り消す（[確かめた内容](references/runtime.md#rcloneを動かすとvmの割り当てが取り消される)）。
> 保存の方法を変えるまでGPUを確保せず、利用者にそう伝えて、[training queue](../training-queue/SKILL.md) か
> [meiji-ia](../tennis-meiji-ia/SKILL.md) での実行を提案する。

入口は `scripts/colab.py` だけ。repo rootかworktreeから、下の形でそのまま実行できる。
GPUを確保するのは `start` だけで、`stop` で解放するまで課金が続く。

## よく使う操作

```bash
# 1. ログイン、残りユニット、Drive、動いているVMを確認する
.agents/skills/tennis-colab/scripts/colab.py doctor

# 2. push済みのcommitでL4を1台確保する（court-workは自分で決める名前）
.agents/skills/tennis-colab/scripts/colab.py start court-work --ref HEAD

# 3. コマンドを実行する。短い処理は --wait で結果まで受け取る
.agents/skills/tennis-colab/scripts/colab.py exec court-work --wait -- nvidia-smi
.agents/skills/tennis-colab/scripts/colab.py exec court-work --wait --script - <<'EOF'
uv sync --locked
.agents/skills/tennis-drive/scripts/drive.py download data/example-v1 data/example-v1
EOF
.agents/skills/tennis-colab/scripts/colab.py exec court-work --job evaluate --persist outputs/task/evaluate/run-id -- \
  .venv/bin/python path/to/evaluate.py --output outputs/task/evaluate/run-id

# 4. 終了を待つ、途中の様子を見る（ジョブ名を省くと最新のジョブ）
.agents/skills/tennis-colab/scripts/colab.py wait court-work
.agents/skills/tennis-colab/scripts/colab.py status court-work
.agents/skills/tennis-colab/scripts/colab.py logs court-work evaluate --lines 100

# 5. ローカルで直してcommit・pushしたら、VMのコードを進める
.agents/skills/tennis-colab/scripts/colab.py setup court-work --ref HEAD

# 6. 解放する（保存していないものがあれば、解放せずに知らせる）
.agents/skills/tennis-colab/scripts/colab.py stop court-work
```

- **`start`** は、CLI・GitHub・Driveを確かめてから確保する。確認だけなら `--dry-run`。
  VMが使うのはGitHubにあるcommitで、手元の未commitの変更は届かない。
- **`exec`** は、ジョブが動き始めたら戻る。手元の端末を閉じても、VMの処理は続く。同時に動かせるのは1つ。
- **`--script FILE`** は、手元のbashスクリプトをそのまま実行する（`-` は標準入力）。引用符を入れ子にしなくてよく、途中で失敗したら止まる。
- **`--persist DIR`** は、checkout内の出力フォルダを1分ごとと終了時に、Driveの同じpathへ保存する。
  コマンド・ログ・コードの差分は、指定しなくても `operations/colab/<session>/<job>` に残る。
- **`wait`** は、終了してDriveへの保存も済むまで待つ。長い処理ではバックグラウンドで実行する。
  成功したらすぐ解放してよいときは `colab.py wait court-work && colab.py stop court-work` とつなぐ。失敗なら、調べられるようにVMが残る。
- 学習は `--persist` ではなく `--runner-output` を使う。設定は[学習の例](references/commands.md#学習)に従う。

## 結果の読み方

`logs` はテキスト。それ以外の結果と、すべての失敗はJSONで、次にすることが `next_step` に出る。

| 終了コード | 意味 | 次にすること |
|---|---|---|
| 0 | 成功。`wait` では、正常に終わってDriveへの保存も済んだこと | |
| 1 | 操作の失敗 | `error` と `next_step` を読む |
| 2 | 引数の誤り | `usage` に正しい形が出る |
| 3 | ジョブが失敗・中止で終わった | `logs` で原因を調べる |
| 4 | まだ終わっていない。`wait` の時間切れや、GPUの空きがない `start` | `next_step` に従い、後でもう一度実行する |

## 守ること

- 使い終えたら必ず `stop` する。`"status": "released"` が返れば、Colabの一覧から消えたことまで確認済み。
- GPUは利用者が指定した種類（指定がなければL4）を使う。空きがなくても、別のGPUやCPUへ替えるのは利用者に聞いてから。
- 成功と報告するのは、`wait` が終了コード0を返してから。同じ処理を投入し直す前に、元のジョブを `status` で見る。
- 長い処理は、最初の保存（`last_saved_at` と、学習ならDrive上のcheckpoint）を確かめてから離れる。
- VMで直したコードは `diff` で手元へ取り出し、ローカルでcommitする。VMの中ではcommitしない。
- データセットや重みは、VMの中で `drive.py` を使って取得する。置き場所と版は [tennis-drive](../tennis-drive/SKILL.md) に従う。
- コマンドに秘密の値を書かない（記録に残る）。鍵、`cli-sessions.json`、rclone設定の中身を、会話・ログ・成果物へ出さない。

## 必要なときに読むもの

| したいこと | 読む文書 |
|---|---|
| 初めて使う、ログインし直す | [初回の準備](references/commands.md#初回の準備) |
| GPUの空きを待つ、ブラウザで接続したVMを使う | [GPUを確保できないとき](references/commands.md#gpuを確保できないとき) |
| 学習を動かす、入力データを取得する | [学習](references/commands.md#学習) |
| 小さなファイルの受け渡し、VMで直したコードの回収 | [ファイルとコード](references/commands.md#ファイルとコード) |
| ジョブを止める、保存をやり直す | [中止と保存](references/commands.md#中止と保存) |
| `start` が中断した、接続が切れた、VMが消えた、ジョブが `unknown` になった | [障害からの再開](references/runtime.md#障害からの再開) |
| 状態・記録・保存の仕組みを知る | [状態と保存の契約](references/runtime.md) |
| 結果を実験記録に残す | [knowledge-control](../knowledge-control/references/record.md#colab-job-from-its-drive-record) |
