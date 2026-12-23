# 状態と保存の契約

## どこに何があるか

| 場所 | 内容 |
|---|---|
| 手元 `~/.local/state/tennis-lab/colab/<session>/` | `state.json`（セッションの状態）、`cli-sessions.json`（公式CLIの登録簿。VMの接続tokenを含む）、`identity`（SSH鍵）、`ssh-proxy.log`（接続失敗の理由）、`jobs/<job>/transport.log`（投入時の記録）、`recovered/`（`stop` が回収した差分） |
| VM `/content/tennis-lab` | commitのcheckout。相対pathとジョブの既定の作業フォルダはここから数える |
| VM `/content/.tennis-colab/<session>/` | 管理用のhelper、Driveの認証設定、ジョブの記録。直接は編集しない |
| Drive `operations/colab/<session>/<job>/` | `request.json`（コマンド）、`source_changes.json`（commitとコードの差分）、`stdout.log`、`status.json` |

登録簿は手で編集しない。Driveの記録は、VMが消えても残る。

## 確保と接続

- 公式CLIは、登録簿にない名前を渡されるとVMを新しく確保する。そのため、接続の前に必ず登録と、Colab側に
  そのVMが実在することを確かめる。VMがなければ失敗し、確保するのは `start` だけに限る。
- 状態確認とファイル操作は、1本のSSH接続を共用する。切れていれば、次のコマンドが自動で張り直す。
- ジョブはSSHではなく、公式CLIの `exec` でNotebook kernelに渡す。Colabはkernelが動いている間だけVMを保つ。
  手元の投入プロセスが消えても、VMのジョブは続く。
- `setup` は、helper・Driveの認証・設定を送り直す。checkoutは `--ref` を付けたときだけ動かす。
  `start` の途中で失敗したときや、手元のスキルを更新したときに使う。

## ジョブの状態

`pending` → `starting` → `running` → `finalizing` → `completed` / `failed` / `cancelled`

| 状態 | 意味 | 次にすること |
|---|---|---|
| `pending` のまま | kernelがまだ受け取っていない | `wait` で待つ。もう始まらないと分かれば知らせるので、`cancel` する |
| `save_failed` | 処理は終わったか止められたが、Driveに保存できていない | 原因を直して `save` |
| `unknown` | workerが結果を残さずに消えた | `recover` |
| `abandoned` | `recover` で片付けた。成否は分からない | 出力を確かめ、必要なら別名でやり直す |

- workerは、Driveへ書けることを確かめてからコマンドを始める。保存していないジョブが残っている間は、次の `exec` を断る。
- 最終の成果物を保存したあとで、`status.json` を終了状態にする。終了状態で `drive_saved_at` があれば、保存は済んでいる。
- PIDはプロセスの開始時刻と組で記録し、別のプロセスに再利用されたPIDを動作中と誤認しない。

## 保存

- 保存に失敗したら、コマンドを止めて `save_failed` にする。VMにしかない結果を増やさないため。
  1回の保存の上限は1時間で、書き込み中のログは、その時点までの内容を保存する。
- `--persist` のフォルダは、最後に存在しないと保存の失敗になる。シンボリックリンクは含められない。
- 同じ場所を2つの保存先に宣言できない。`--runner-output` の下をworkerが実行中に触ることはない。
- コードの記録は、追跡中のファイルの差分と、小さな新規ファイル（合計16MiBまで）を対象にする。`data/` `ckpt/` `outputs/`
  `.cache/` `.venv/` の下は対象外で、Driveで管理する。鍵らしい名前のファイルも記録しない。

## 解放

`stop` は、全ジョブの保存を確かめ、コードの差分を手元に回収してから解放し、Colab側の一覧から消えたことを確かめる。
次の場合だけ、回収せずに解放する。

- 準備が一度も終わっていない（ジョブを実行できないので、失われるものがない）
- ColabがすでにVMを終了していた
- `--discard` を付けた

回収できないファイル（鍵らしい名前やシンボリックリンク）があると、名前を示して止まる。

## 障害からの再開

- **`start` が途中で失敗した:** VMが確保済みなら、JSONの `next_step` にそう出る。原因を直して `setup` で続けるか、`stop` で解放する。
- **`start` が中断された（時間切れなど）:** 同じ `start` をもう一度実行する。確保だけ済んだVMがあれば、新しく確保せずに知らせる。
  そのVMで続けるなら `--vm <VMの名前>` を付ける。
- **手元に記録のないVMがある:** `doctor` の `vms_without_a_session_here` に出る。ブラウザのノートブックや別のPCのものかもしれない。
  利用者に確かめてから、`start --vm` で使うか、`colab.py stop <VMの名前> --discard` で解放する。
- **接続できない:** もう一度同じコマンドを実行する。続くときは `doctor` でVMの有無を見る。VMのジョブは続いているので、投入し直さない。
- **VMが消えた:** Driveの `operations/colab/<session>/` と出力先で、最後に保存されたcheckpointを確かめる。新しい名前のセッションで、
  同じcommit・データ・設定を用意し、そこから再開する。メモリ上の状態は戻らない。
- **`start` や保存のたびにVMが消える:** 確保し直さず、利用者に知らせる。2026年12月以降、VMで `rclone` を動かすとColabが
  VMを終了させる、という[報告](https://github.com/googlecolab/google-colab-cli/issues/364)がある。
  実行ファイルの改名などで検知を避けることはしない。
- **ジョブが `unknown` になった:** `recover` は、workerの不在を確かめ、残ったコマンドを強制終了してから保存する。動いているworkerには使えない。
  PIDと開始時刻が一致しない、または記録がないときは、別のプロセスを止めないように拒否する。
- **実行が失敗した:** セッションは残る。`logs` を読み、同じVMで直して別のジョブ名で実行する。
