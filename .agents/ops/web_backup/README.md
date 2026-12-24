# 本番 Web の DB の毎日のバックアップ

公開サイトの PostgreSQL、C16 の登録ファイル、配置していればポイント映像を、毎日 04:00（日本時間）に D: の外へ保存する。
アカウント・承認・同意・選手表示名は統計の再構築では作り直せず、DB は D: 上の WSL の仮想ディスクにしかない。

秘密の値と実際の保存先は、このリポジトリに書かない。

## 設定

`~/.config/tennis-web-production/backup.env` を権限 600 で置く。5つのキーをすべて書く。

| キー | 値 |
|---|---|
| `TENNIS_WEB_DB_CONTAINER` | 本番の DB コンテナの名前 |
| `TENNIS_WEB_BACKUP_DIR` | 保存先の絶対パス。先に作っておく |
| `TENNIS_WEB_BACKUP_KEEP` | 残す世代数（1以上） |
| `TENNIS_WEB_C16_DIR` | API と同じ C16 の登録ディレクトリ。使っていなければ空にする |
| `TENNIS_WEB_MEDIA_ROOT` | API と同じ映像のディレクトリ。使っていなければ空にする |

ファイルかキーが欠けていれば失敗する。保存先が次のどれかでも失敗し、別の場所には書かない。

- 存在しない
- D: にある（WSL のルートと同じディスク、または Windows の D:）
- `tmpfs` などの一時領域にある（保管ディスクがマウントされていないときにこうなる）
- 権限を保存しないディスクにある（Windows のドライブなど。ダンプにはメールアドレスが入るので、ほかの利用者に読ませない）

`backup.env` は `api.env` の値の写しで、自動では追従しない。映像の配信を始めたら `TENNIS_WEB_MEDIA_ROOT` にも同じ値を書く。
書くまで映像は保存されず、失敗にもならない。

## 導入と実行

[運用ジョブの制御](../ops_control/README.md)の対象 `web-backup` として扱う。メイン checkout で実行する。

```bash
tl ops install web-backup
tl ops run web-backup          # その場で1回。終わるまで待つ
tl ops logs web-backup --lines 20
tl ops on web-backup           # 毎日の実行を有効にする
```

確認: ログの最後に `"outcome": "success"`、世代の名前、`rows`（アカウントと試合の件数）が出る。保存先では次が通る。

```bash
(cd "$TENNIS_WEB_BACKUP_DIR/<世代>" && sha256sum -c SHA256SUMS)
```

1回の流れは次のとおり。

1. DB と保存先が使えるまで、最長5分待つ。PC の起動直後は、どちらも準備中のことがある。
2. `.partial-<時刻>` に `tennis_web_dev.dump`・`c16.tar`・`media.tar` を書く。API は止めなくてよい。
3. チェックサムを取り、同じ内容のダンプを最後まで読む。アカウントと試合の表がないときと、アカウントが0件のときは失敗する。
4. `SHA256SUMS` を付け、`<UTC の時刻>` の名前に変えて確定する。
5. 古い世代から、残す数を超えた分を消す。`SHA256SUMS` のない名前や、ほかの形の名前には触れない。
   同じ形の名前なら、手で写したものも消す対象になる。残したいものは別の名前にする。
   PC の時計がずれて未来の日付の世代があるときは、何も消さずに失敗し、その名前を示す。

途中で失敗すると、書きかけだけを消し、古い世代は1つも消さずに失敗で終わる。Windows に通知が出る。
自動ではやり直さず、次は翌日になる。原因を直したら `tl ops run web-backup` で取り直す。
同じ世代数を手動の実行とも共有するので、続けて何度も実行すると古い日付の世代が早く消える。

## 復旧を試す

使い捨ての DB へ復旧し、版の差がないことと API が読めることを確かめる。DB はメモリ上に作り、最後にコンテナごと消す。
本番には触れない。[restore-check.sh](../../../src/tennis_web/deployment/restore-check.sh) は同じツリーの `.venv` を使うので、
本番で動かしているものと同じコミットから実行する。

```bash
bash src/tennis_web/deployment/restore-check.sh "$TENNIS_WEB_BACKUP_DIR/<世代>"
```

成功すると、アカウントと試合の件数、復旧と API の起動にかかった秒数を表示する。件数が本番と大きく違わないことを見る。
2026-12-24 に本番の最初の世代で試したときは、復旧に5秒、API の起動に107秒かかり（ほかの処理で混んでいた）、件数は本番と一致した。
バックアップを始めたときと、DB の版を上げた更新のあとに実行する。

## 本番を復旧する

元のコンテナとボリュームは、確認が終わるまで消さない。
D: ごと失ったときは `postgres.env`（`POSTGRES_USER`・`POSTGRES_PASSWORD`・`POSTGRES_DB`）と `api.env` もない。秘密管理先の控えから戻すか、
[環境変数の表](../../../src/tennis_web/deployment/README.md#環境変数)に従って新しい値で作り、`TENNIS_WEB_API_SECRET` は Vercel 側も同じ値に変える。

1. トンネルと API を止め、元の DB コンテナを止める。

   ```bash
   systemctl --user stop tennis-web-production-tunnel.service tennis-web-production-api.service
   docker stop --timeout 60 "$old"
   ```

2. 空の PostgreSQL 17 を、新しい名前とボリュームで作る。`$port` は `api.env` の接続先と同じにする。

   ```bash
   root=~/.config/tennis-web-production
   docker run --detach --name "$new" --restart unless-stopped --env-file "$root/postgres.env" \
     --label org.tennis-lab.role=tennis-web-production \
     --publish "127.0.0.1:$port:5432" --volume "$new-data:/var/lib/postgresql/data" postgres:17
   docker exec "$new" pg_isready -h 127.0.0.1 -U tennis_web_builder -d tennis_web_dev     # accepting connections
   ```

3. 復旧する。最後に `restore: ok; accounts=… matches=…` が出る。この行が出なければ失敗。原因を直し、2 で作ったコンテナとボリュームを作り直してからやり直す。
   チェックサムが合わないときと、DB が空でないときは、書き込む前に止まる。

   ```bash
   bash src/tennis_web/deployment/restore.sh "$TENNIS_WEB_BACKUP_DIR/<世代>" "$new"
   ```

4. 読み取り用と申請用のロールに、`api.env` と同じパスワードを付ける。バックアップにパスワードは入っていない。

   ```bash
   for role in tennis_web_reader tennis_web_requester; do
     docker exec -it "$new" psql -X -U tennis_web_builder -d tennis_web_dev -c "\\password $role"
   done
   ```

5. 登録ファイルを失っていれば、空のディレクトリへ `c16.tar`・`media.tar` を `tar -xf … -C …` で戻す。
6. 復旧した行に合わせて試合の一覧を公開し直す（[deployment README](../../../src/tennis_web/deployment/README.md#ローカル-api) の `publish-match-list`）。
7. API、トンネルの順に起動する。`/healthz` が 200、公開サイトで試合の一覧と試合ページが開くことを確かめる。
8. `backup.env` の `TENNIS_WEB_DB_CONTAINER` を新しい名前に変え、`tl ops run web-backup` が成功することを確かめる。

## 検証

```bash
bash .agents/ops/pytest_locked.sh -n 1 tests/unit/agents_ops/test_web_backup.py
bash .agents/ops/pytest_locked.sh -n 1 tests/integration/agents_ops/test_web_backup_restore.py   # Docker を使う
```

後者は合成データの使い捨てコンテナで、バックアップ・復旧・API の起動までを実際に行い、作ったコンテナを消す。CI では動かない。
