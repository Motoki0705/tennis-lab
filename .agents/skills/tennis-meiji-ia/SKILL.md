---
name: tennis-meiji-ia
description: Run tennis-lab GPU and CPU jobs on the shared A100 server meiji-ia from WSL with one command, scripts/meiji_ia.py. Use for Meiji VPN access, finding or building an environment, submitting, waiting for, reading, fetching, cancelling and cleaning up runs, summing GPU hours, and recovering interrupted runs.
---

# Tennis Lab on meiji-ia

meiji-ia は A100 80 GB 1基の共有サーバーで、GPU を使う処理は LSF の gpu キューで1件ずつ動く。
接続から片付けまでを WSL の `scripts/meiji_ia.py` で行う。どの worktree からでも使え、
サーバー上のパスや LSF ID を調べる必要はない。

## 標準の流れ

```bash
# 1. GPU の使用状況と、この commit で使える作業ルート（usable_roots）を確かめる
.venv/bin/python scripts/meiji_ia.py doctor
# 2. commit と push を済ませた HEAD を投入し、返ってきた run_id を控える
.venv/bin/python scripts/meiji_ia.py submit --root "$root" --session "$session" --issue "$issue" \
  --provider claude --outputs "outputs/$task/$purpose/$experiment" -- python -m "$module" --seed 0
# 3. 終わるまで待つ。終了コードは completed なら 0、それ以外の終わり方なら 1
.venv/bin/python scripts/meiji_ia.py wait "$run_id"
# 4. 記録と成果物を "$dir/$run_id/" に取得する
.venv/bin/python scripts/meiji_ia.py fetch "$run_id" --to "$dir"
```

- 作業ルートは、環境と run をまとめた `/hpc_share/$USER/<名前>`。名前だけで指定する。
  使えるものがなければ `bootstrap --root <新しい名前>` で作る（約10分）。
- `--session` は、Drive の記録と GPU 時間をまとめる名前。同じ実験では同じ名前にする（例: `mono-fm-4891`）。
- コマンドは投入した commit の worktree で動く。成果物は `$TENNIS_MEIJI_IA_OUTPUT_DIR` に書く。
  成功すると Drive の `<--outputs>/<run_id>/` に自動で送り、照合してから `completed` になる。
- `wait` はバックグラウンドで実行し、終了の通知を待つ。VPN が切れても Drive の記録で待ち続けるので、
  確認のループは要らない。
- 終わった run の worktree は、結果にかかわらず[自動で消える](references/jobs.md#終わった後の片付け)。コマンドが
  worktree の中に作ったファイルがあれば残し、`status "$run_id"` の `worktree_kept` に理由と次の操作を出す。
- 結果は JSON で返る。失敗したときは `reason` が理由、`next` が次の操作を示す。

## コマンド

| コマンド | 用途 |
|---|---|
| `doctor [--root NAME]` | 接続、GPU、キュー、空き容量、作業ルートの一覧。`--root` を付けると環境物と Drive への書き込みも調べる |
| `bootstrap --root NAME` | 作業ルートの環境を CPU キューで作り、使えるまで待つ。途中で切れたら同じコマンドで続ける |
| `submit --root NAME … -- COMMAND` | 投入する。途中で接続が切れても二重には投入しない |
| `status [RUN_ID]` | 全作業ルートの run の一覧、または1件の記録とログの末尾。SSH に届かなければ Drive を読む |
| `wait RUN_ID [--timeout 分]` | 終わるまで待つ。時間切れは終了コード 124 |
| `logs RUN_ID [--lines N]` | ログの末尾を表示する |
| `fetch RUN_ID [PATH…] --to DIR` | 記録と成果物、または run 内の指定したパスを取得する。SSH に届かなければ Drive から取る |
| `cancel RUN_ID` | 取り消す。`lost` になった run の記録を閉じるときにも使う |
| `cleanup RUN_ID…｜--issue N｜--all` | 自動で消えなかった worktree を調べ、`--apply` で消す。未回収のファイルがあれば残す |
| `usage [--issue N] [--since 日付]` | Issue と session ごとの GPU 時間 |
| `vpn connect｜wait｜disconnect` | [VPN](references/setup.md#vpn) の操作と接続待ち |

`submit` の主な指定。全体は `submit --help` で見られる。

| したいこと | 指定 |
|---|---|
| 前の run が成功したら続けて動かす | `--after RUN_ID`。前の run が失敗すると、実行せずに `cancelled` になる |
| GPU が空いているときだけ投入する | `--if-idle`。使用中なら終了コード 75 |
| GPU を使わない処理を動かす | `--queue cpu --cpus 8 --mem 32G` |
| Drive の入力を使う | `--input data/…`。[入力の約束](references/jobs.md#入力) |
| 1つのジョブで GPU プロセスを複数動かす | `--gpu-mode shared` |
| 実行時間に上限を付ける | `--wall-minutes 600`。達するとコマンドを止め、`failed`（`time_limit`）で終わる |
| 中断した run の続きとして記録する | `--resume-of RUN_ID`。[再開の手順](references/recovery.md#再開) |

## 守ること

- GPU は gpu キューのジョブの中だけで使う。投入の前に `doctor` で確かめ、他の利用者が使っていれば空くまで待つ。
- 他の利用者の処理にはシグナルを送らない。
- データは `/hpc_share/$USER` だけに置く。`/tmp` と `/var/tmp` はサーバーの全員が使うシステムディスクで、データの置き場ではない
  （12 月 28 日に管理者から連絡があった）。速さのために写すこともしない。自分の使用量は `doctor` の `disks.system.mine_gb` に出る。
- `/hpc_share` の読み出しは、自分のジョブと転送の合計で 150 MB/s 以下にする。サーバーの全員が使う回線の約半分に当たる。
  広い場所に `find` をかけず、分かっているパスだけを読む。
- サーバーには GitHub の書き込み権限を置かない。サーバーで作った commit は [WSL で受け取って](references/setup.md#サーバー上で作業する) PR にする。
- VPN を切るのは、[今回始めた接続](references/setup.md#vpn)で、ほかに使う作業がないときだけにする。
- コマンド、ログ、記録は Drive に残る。認証情報を含めない。
- 公開する文章ではホストを `meiji-ia`、個人のパスを `$USER` と書く。CLI の出力は置き換え済み。

## 参照

- [ジョブの約束](references/jobs.md): 環境変数、入力と成果物、GPU の開始前判定、状態と記録
- [復旧](references/recovery.md): 記録だけ残った run、保存の失敗、学習の再開
- [接続](references/setup.md): VPN、SSH、サーバー側の Drive 設定
- [実行環境](references/environment.md): 作業ルートの構成と環境の固定方法
- 成果物の配置と回収は [tennis-drive](../tennis-drive/SKILL.md)、実験結果の登録は
  [knowledge-control](../knowledge-control/references/record.md#meiji-ia-run-from-its-drive-record)
