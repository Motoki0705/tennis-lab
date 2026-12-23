# 本番 API の運用

公開サイトが読む API は、この PC の systemd user unit で動く。動かすコードと Python 環境はコミットごとに
1つのディレクトリへ置き、`current` のリンクで切り替える。開発用の共有 `.venv` を更新しても、本番の環境は変わらない。
画面側（Vercel）の公開は [README の Vercel](README.md#vercel) を参照する。

秘密の値、トンネルの ID、接続先は、このディレクトリやリポジトリに書かない。

## 配置

`~/.config/tennis-web-production/`（所有者だけが読める）に置く。

| パス | 内容 |
|---|---|
| `releases/<コミット>/` | `git archive` で取り出した `src`・`pyproject.toml`・`uv.lock` と、その `uv.lock` から作った `.venv`。`SHA256SUMS` があるものだけが完成品で、`CHECKED` は確認に通ったことがある印 |
| `current` / `previous` | 稼働中の版と、その前に確認に通っていた版への相対リンク。手で張り直さない |
| `api.env` | API の環境変数 |
| `admin.env` | DB の版の更新と管理コマンドで使う環境変数 |
| `tunnel.yml` | `cloudflared` の設定。`tunnel` と `credentials-file` を含む |
| `c16/` | [C16 観測ファイル](README.md#c16-観測ファイルの登録)。リリースの外に置き、切り替えの前後で共有する |

unit は [systemd/](systemd/) にある。切り替えのたびにリリースの中のものを `~/.config/systemd/user/` へ写すので、
巻き戻すと unit も元の版に戻る。写した先は直接編集しない。DB は Docker のコンテナで、unit では管理しない。

### 環境変数

| ファイル | キー |
|---|---|
| `api.env` | `TENNIS_WEB_API_PORT`、`TENNIS_WEB_DATABASE_URL`、`TENNIS_WEB_REQUEST_DATABASE_URL`、`TENNIS_WEB_API_SECRET`、`TENNIS_WEB_C16_DIR`。映像を配信するときは `TENNIS_WEB_MEDIA_ROOT`・`TENNIS_WEB_MEDIA_ORIGIN`・`TENNIS_WEB_MEDIA_SECRET` も |
| `admin.env` | `TENNIS_WEB_ADMIN_DATABASE_URL` |

意味は [README の環境変数](README.md#環境変数) にある。`TENNIS_WEB_API_PORT` は API が待ち受けるポートで、
`tunnel.yml` の転送先と同じ値にする。未設定なら、切り替えの前に止まる。
`PYTHONPATH` は書かない。書いても unit が取り除く。

### Python 環境

`pyproject.toml` の依存グループ `web` と `cpu` だけを入れる。版は `uv.lock` で決まる。
`web` に足りない依存は [test_production_environment.py](../tests/test_production_environment.py) が検出する。
対象は API、Web の管理コマンド、両スキーマの `db upgrade` まで。試合の取り込みと統計の生成は開発環境で行う。

大きさは約1.3GB で、うち約0.8GB は CPU 版の torch。API は計算に使わないが、`src/utils` の幾何・物理の部品が起動時に読み込む。
`uv` のキャッシュとハードリンクで共有するため、`uv.lock` が同じなら2つ目以降の実際の増加は数百MBに収まる。
共有しているファイルを直接書き換えると全部の環境に及ぶ。切り替えのたびに、`SHA256SUMS` との照合と import の確認をし、
通らなければ API に触れずに止まる。

## 更新

メイン checkout の `main` を最新にしてから行う。`release.sh` は [release.sh](release.sh) を指す。

```bash
release=src/tennis_web/deployment/release.sh
root=~/.config/tennis-web-production
bash "$release" status
```

1. **作る**: API を動かしたまま、新しいリリースを用意する。依存の照合と import の確認に通ると、コミットを表示する。

   ```bash
   new=$(bash "$release" build origin/main) && echo "$new"
   ```

   確認: `bash "$release" status` に `built <コミット>` が出る。

2. **DB の版を比べる**: 何も表示されなければ、4 へ進む。

   ```bash
   for versions in src/tennis_scene/analytics/db/migrations/versions src/tennis_web/backend/migrations/versions; do
     diff -rq -x __pycache__ "$root/current/$versions" "$root/releases/$new/$versions"
   done
   ```

3. **DB の版を上げる**（差があるときだけ）: ここから 4 が終わるまで API は止まる。
   [バックアップ](README.md#バックアップと復旧)を取り、チェックサムが通ることを確かめてから始める。

   ```bash
   systemctl --user stop tennis-web-production-api.service
   (
     set -e
     cd "$root/releases/$new"
     set -a; source "$root/admin.env"; source "$root/api.env"; set +a
     unset PYTHONPATH
     DATABASE_URL="$TENNIS_WEB_ADMIN_DATABASE_URL" .venv/bin/python -m src.tennis_scene.analytics db upgrade
     .venv/bin/python -m src.tennis_web.backend.admin db upgrade
     for grants in init-reader init-auth; do
       docker exec -i "${TENNIS_WEB_DB_CONTAINER:?}" psql -X -v ON_ERROR_STOP=1 \
         -U tennis_web_builder -d tennis_web_dev < "src/tennis_web/deployment/$grants.sql"
     done
     .venv/bin/python -m src.tennis_web.backend.admin publish-match-list
   )
   ```

   `TENNIS_WEB_DB_CONTAINER` には本番の DB コンテナの名前を入れておく。
   途中で失敗したら `rollback` は使わない。まだ切り替えていないので、今の版よりさらに前へ戻ってしまう。
   バックアップから DB を戻し、`systemctl --user start tennis-web-production-api.service` で今の版を起動する。
   確認: 全体の終了値が 0 で、最後に公開した試合の ID が表示される。
   版によっては統計の再生成が要る（[既存 DB の分析スキーマを更新する](README.md#既存-db-の分析スキーマを更新する)）。

4. **切り替える**: リンクと unit を差し替えて API を再起動し、確認まで行う。止まる時間は起動にかかる10秒前後。
   起動しないときは、最長2分待ってから失敗し、戻すコマンドを表示する。待たずに `Ctrl+C` で止めて戻してもよい。

   ```bash
   bash "$release" activate "$new"
   ```

   次をすべて満たすと、終了値 0 で `<コミット> is serving` を表示する。1つでも満たさなければ理由を出して失敗する。

   - `/healthz` が 200（両スキーマを読める）
   - 認証なしの `/v0/matches` が 401
   - プロセスの作業ディレクトリが新しいリリースで、`PYTHONPATH` がなく、ホームの下から読み込んだライブラリがすべてその `.venv` のもの

5. **公開側を確かめる**: ブラウザで公開サイトにログインし、試合の一覧と試合ページを開く。

6. **片付ける**: 問題がなければ、`current` と `previous` 以外を消す。
   巻き戻した直後のように2つが同じ版のときは、何も消さずに止まる。次の版へ切り替えた後に行う。

   ```bash
   bash "$release" prune
   ```

## 巻き戻し

```bash
bash ~/.config/tennis-web-production/current/src/tennis_web/deployment/release.sh rollback
```

`previous` のコード・Python 環境・unit に同時に戻し、更新の 4 と同じ確認をする。`previous` は変わらないので、
途中で止まったら同じコマンドをもう一度実行する。何度実行しても同じ版に戻る。先の版へ進むときは `activate <コミット>` を使う。

「was changed after it was built」か「cannot be started」で拒否された版は、メイン checkout から作り直す:
`rm -rf "$root/releases/<コミット>"` の後に `build <コミット>`、`activate <コミット>`。稼働中の版なら、その間の API は失敗することがある。

更新で DB の版を上げていた場合、古いコードは新しい版の DB を読めないことがある。API を止め、更新の 3 の前に取った
[バックアップから復旧](README.md#バックアップと復旧)した DB へ `api.env` の接続先を向けてから `rollback` を実行する。

## 起動・停止・状態

```bash
systemctl --user status tennis-web-production-api.service tennis-web-production-tunnel.service
bash src/tennis_web/deployment/release.sh check      # 稼働中のものが current と一致するか
```

止めるときはトンネル、API、DB の順、起動するときは逆の順に行う。

```bash
systemctl --user stop tennis-web-production-tunnel.service tennis-web-production-api.service
systemctl --user start tennis-web-production-api.service && systemctl --user start tennis-web-production-tunnel.service
```

トンネルの確認: `systemctl --user is-active tennis-web-production-tunnel.service` が `active` で、公開サイトから試合の一覧を開ける。
user manager には `network-online.target` がないので、unit はネットワークの準備を待たない。
`cloudflared` は接続できるまで再試行し、API は DB につながるまで `/healthz` に 503 を返す。

## 新しい PC に置く

1. `~/.config/tennis-web-production/` を権限 700 で作り、`api.env`・`admin.env`・`tunnel.yml` を権限 600 で置く。
2. `build` でリリースを作る。
3. 切り替えて、PC の起動時に動くようにする。

   ```bash
   bash src/tennis_web/deployment/release.sh activate "$new"
   systemctl --user enable tennis-web-production-api.service
   systemctl --user enable --now tennis-web-production-tunnel.service
   ```

   確認: 両方の unit で `systemctl --user is-enabled` が `enabled`、`is-active` が `active` を返し、公開サイトを開ける。
