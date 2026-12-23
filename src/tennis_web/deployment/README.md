# Tennis Web deployment

開発用の DB と API、Vercel の設定を扱う。公開サイトの API の配置・更新・巻き戻しは [本番 API の運用](production.md) を参照する。

## 開発用 PostgreSQL 17

[目録から統計を作る手順](../../tennis_scene/analytics/README.md#build-statistics-from-a-published-match)を使います。
Web の構築では `--database keep` と、監査済み方針の `--fact-policy FILE` または `--derive-fact-policy` を指定します。
`STATISTICS_ROOT` は統計の出力先です。次の値を API の設定と観測ファイルの登録に使います。

```bash
export OUT="$STATISTICS_ROOT/reviewed_sequence"
export TENNIS_WEB_DB_CONTAINER=$(jq -er .container "$OUT/database.json")
export TENNIS_WEB_DB_PORT=$(jq -er .port "$OUT/database.json")
```

Docker、`jq`、`uv.lock` で同期した `.venv` が必要です。既存の専用開発DBへ取り込む場合は
`build-match.sh MATCH_DIRECTORY [--prepare]` も使えます。`OUT`、
`TENNIS_WEB_DB_{CONTAINER,OWNER,VOLUME,PORT}` と `FACT_POLICY` を指定します。
`--prepare` は分析用の入力をDBへ保存する入口です。この場合の `FACT_POLICY` は省略できます。
共有DB名を拒否し、所有者ラベル・ボリューム・ループバックポート・接続先クラスタを照合します。

## ローカル API

最初に [backend 用の環境変数](.env.example) を `.env.local` にコピーし、後述の表に沿って値を設定します。各接続 URL に上記の専用ポートを指定します。管理用 URL は `tennis_web_builder`、読み取り用 URL は `tennis_web_reader`、申請用 URL はこの手順で用意する `tennis_web_requester` を使います。打点と着地点を確認する場合は、API の起動前に [C16 の観測ファイル](#c16-観測ファイルの登録) を登録します。

```bash
set -a
source src/tennis_web/deployment/.env.local
set +a
DATABASE_URL="$TENNIS_WEB_ADMIN_DATABASE_URL" .venv/bin/python -m src.tennis_scene.analytics db upgrade
.venv/bin/python -m src.tennis_web.backend.admin db upgrade
.venv/bin/python -m src.tennis_web.backend.admin publish-match-list
docker exec -i "$TENNIS_WEB_DB_CONTAINER" \
  psql -X -v ON_ERROR_STOP=1 -U tennis_web_builder -d tennis_web_dev \
  < src/tennis_web/deployment/init-auth.sql
docker exec -it "$TENNIS_WEB_DB_CONTAINER" \
  psql -X -U tennis_web_builder -d tennis_web_dev -c '\password tennis_web_requester'
env -u TENNIS_WEB_ADMIN_DATABASE_URL \
  .venv/bin/python -m uvicorn src.tennis_web.backend.app:app --host 127.0.0.1 --port 8000 --no-access-log
```

`\password` に、申請用 URL 用に用意したパスワードを入力します。`curl --fail http://127.0.0.1:8000/healthz` が `{"status":"ok"}` を返すと両スキーマを読み取れます。申請用ロールは、申請とアカウントの一部の列への記録・照会、およびセッションの発行・照会・削除に必要な権限を持ちます。短期の再生URLはクエリに署名を含むため、APIと中継のアクセスログにはクエリを書き出さないよう設定します。

Web の版は `tennis_web.alembic_version` に記録します。更新したら上の `init-auth.sql` を再実行し、新しいテーブルの権限を適用します。`0002_web_sessions` を初めて適用した場合、利用者は Google で再ログインします。`.venv/bin/python -m src.tennis_web.backend.admin db downgrade base` は Web のアカウント・申請・権限・同意・セッション・選手表示名を削除し、Web スキーマを取り除きます。analytics の版とテーブルは独立しています。

### 既存 DB の分析スキーマを更新する

バックアップを取り、APIとDBを書き換える処理を止めてから、管理 URL で analytics の `db upgrade` を実行します。`0017_annotation_names` は既存行のIDを保ったまま、注釈の列・制約・値を更新します。試合ごとに同じ入力と集計の採否方針で [選手位置の保存](../../tennis_scene/analytics/README.md#sample-player-positions-in-a-reviewed-sequence) と [統計の生成](../../tennis_scene/analytics/README.md#regenerate-statistics-and-inspect-a-cell) を実行してください。入力の指紋には改名したフィールドが含まれます。集計後に `publish-match-list` を実行し、APIを起動します。

### 選手表示名を管理する

管理用 DB 接続で次のコマンドを実行します。試合と選手IDは `players` の出力で確認します。表示名を省略すると端末の非表示入力で登録でき、実名をコマンド履歴に残さずに済みます。

```bash
admin=(.venv/bin/python -m src.tennis_web.backend.admin)
"${admin[@]}" players "$MATCH_ID"
"${admin[@]}" set-player-name "$PLAYER_ID" --match-id "$MATCH_ID"
"${admin[@]}" list-player-names
"${admin[@]}" delete-player-name "$PLAYER_ID" --match-id "$MATCH_ID"
```

表示名は `tennis_web.player_profiles` に保存され、所有チームと識別スコープ内で同じ選手に適用されます。更新内容は次の API 取得から反映されます。試合の選手別集計を追加するには、保存済み世代と同じ入力で [`metrics generate`](../../tennis_scene/analytics/README.md#regenerate-statistics-and-inspect-a-cell) を再実行します。テスト、ソース、PRには架空の名前を使います。

一覧の公開には analytics の `0014_published_match_summaries` と、API と同じ C16 登録を使います。既存 DB は版を更新して `publish-match-list` を実行すると、保存済みの集計から一覧を作成できます。入力や集計を更新した試合だけを公開するときは、`.venv/bin/python -m src.tennis_web.backend.admin publish-match-list <match_contexts.id>` を実行します。

### C16 観測ファイルの登録

一覧の公開とAPIの起動の前に、構築で生成された観測ファイルを登録します。

```bash
export TENNIS_WEB_C16_DIR="$OUT/c16"
mkdir -p "$TENNIS_WEB_C16_DIR"
c16_digest=$(sha256sum "$OUT/player-observations.json" | cut -d ' ' -f1)
ln -s "$(realpath "$OUT/player-observations.json")" "$TENNIS_WEB_C16_DIR/$c16_digest.json"
```

API は起動時にファイル内容をファイル名の SHA-256 と照合し、不一致なら起動に失敗します。ディレクトリの指定は任意です。試合の入力 SHA-256 が未登録の場合も試合概要と詳細は取得でき、打点と着地点は `null` になります。

### Google アカウントで申請して閲覧する

1. Google Cloud で Web アプリケーション用の OAuth クライアントを作成し、ローカルの承認済みリダイレクト URI に `http://localhost:3000/api/auth/callback/google` を登録します。OAuth アプリをテストとして運用する場合は、利用する Google アカウントをテストユーザーに加えます。[Google プロバイダーの設定](https://authjs.dev/getting-started/providers/google)
2. [frontend 用の環境変数](../frontend/.env.example) を同じディレクトリの `.env.local` にコピーします。`TENNIS_WEB_DATA_SOURCE=api`、`TENNIS_WEB_AUTH_MODE=required`、`TENNIS_WEB_API_ORIGIN=http://127.0.0.1:8000`、`AUTH_URL=http://localhost:3000` を設定し、署名用の秘密と Google の資格情報を表に沿って設定します。`AUTH_SECRET` と API 署名用の秘密は別々に生成します。たとえば、各値を `openssl rand -hex 32` で生成できます。
3. `src/tennis_web/frontend` で `npm ci` と `npm run dev -- --hostname 127.0.0.1` を実行します。ブラウザで `http://localhost:3000/matches` を開いて Google ログインし、「アクセスを申請」を押して承認待ちを確認します。
4. 管理者はリポジトリルートで申請を確認し、利用者本人と閲覧を許す選手・試合の対応を確認してから承認します。次のコマンドの `ACCOUNT_ID` は申請の `id`、`MATCH_ID` は analytics の数値 ID、`OPERATOR` は承認者を表す名前です。選手の対応付けには `players` の出力にあるチーム ID、identity scope、global player ID を使います。`grant-match` は試合を個別に許可するときに使います。
5. 利用者はサイドバーの試合一覧に対象の試合だけが表示されることを確認します。公開への同意を確認した範囲は `media-consent` で記録します。

```bash
admin=(.venv/bin/python -m src.tennis_web.backend.admin)
"${admin[@]}" requests --status pending
"${admin[@]}" players "$MATCH_ID"
"${admin[@]}" link-player "$ACCOUNT_ID" "$TEAM_ID" "$IDENTITY_SCOPE" "$PLAYER_ID"
"${admin[@]}" grant-match "$ACCOUNT_ID" "$MATCH_ID"
"${admin[@]}" approve "$ACCOUNT_ID" --by "$OPERATOR"
"${admin[@]}" media-consent "$ACCOUNT_ID" "$MATCH_ID" grant --by "$OPERATOR"
```

同意を撤回する場合は `media-consent` の `grant` を `withdraw` に変更します。アカウントを停止する場合は `"${admin[@]}" stop "$ACCOUNT_ID" --by "$OPERATOR"` を実行します。`requests` は申請日時と承認・停止の記録を表示します。

ログインで発行するセッションの有効期間は 30 日です。アクセス画面からログアウトすると、そのセッションと紐付く API トークンが失効します。管理者が停止すると、そのアカウントの全セッションが失効します。以後の API リクエストと画面遷移で閲覧を拒否します。

### ポイント映像を配置する

配信を許可できるポイントごとのMP4を、Git管理外の `TENNIS_WEB_MEDIA_ROOT/m-<試合ID>/p-<ポイントID>.mp4` に置きます。`/matches/m-…?point=p-…` が指す試合とポイントのIDを使います。管理用DBでは `points.clip_id` から `clips.id` を引き、`clips.clip_id` で元映像を確認できます。クリップに対象の1ポイントだけが収録されている場合は、試合内の `clips/clip_NNN/media/cam0.mp4` をコピーできます。複数ポイントを含む素材は許可したポイントの範囲を切り出します。ブラウザで再生できるH.264のMP4を使います。

```bash
# MATCH_ID、POINT_ID は数字。POINT_MP4 は確認したローカル映像の絶対パス。
install -d -m 700 "$TENNIS_WEB_MEDIA_ROOT/m-$MATCH_ID"
install -m 600 "$POINT_MP4" "$TENNIS_WEB_MEDIA_ROOT/m-$MATCH_ID/p-$POINT_ID.mp4"
```

backendの `.env.local` で `TENNIS_WEB_MEDIA_ROOT`、`TENNIS_WEB_MEDIA_ORIGIN=http://127.0.0.1:8000`、`TENNIS_WEB_MEDIA_SECRET` を設定してAPIを起動します。`TENNIS_WEB_MEDIA_SECRET` はAPI署名とは別に `openssl rand -hex 32` などで生成します。映像配信を使わない場合は3変数の設定を省きます。映像用ディレクトリはAPIの実行ユーザーだけが読めるようにし、配信ファイルは通常ファイルとして配置します。DBを新しく取り込んでIDを振り直した場合は、映像と新しい試合・ポイントIDの対応を確認してから配置します。

### ローカルの表示確認と停止

1. ログイン済みのブラウザで `/matches` から対象の試合を開き、選手を選んで試合ページを確認します。
2. 「試合の流れ」でポイントを選び、開いた引き出しで「映像を読み込む」を押します。開発者ツールのNetworkで、発行の応答はfrontendの `/api/matches/.../media`、映像の `200` または `206` は配信元の `/media/v0/.../video` から返ることを確認します。URLのクエリを除いて記録します。
3. frontendを起動したままAPIを `Ctrl+C` で止め、試合画面を再読み込みします。「試合データに接続できません」が出たら、同じ設定でAPIを起動し直して「再試行」を押します。`409 metrics_stale` で「試合の集計を更新する必要があります」が出た場合は、保存した入力ポリシーで `metrics generate` を実行し、`publish-match-list` で一覧を更新してから再試行します。
4. 閲覧を終了する場合は、frontendとAPIを `Ctrl+C` で停止し、専用DBを `docker stop "$TENNIS_WEB_DB_CONTAINER"` で止めます。コンテナ作成時のボリュームを指定すると同じDBで再開できます。

## バックアップと復旧

管理操作や再集計を止め、専用Web DBのダンプ、C16登録内容、ポイント映像をアクセス制限のあるストレージに保管します。Web専用スキーマのアカウント・承認・同意と、映像の対応を同じバックアップに含めます。環境変数の秘密は秘密管理先に保管します。

```bash
umask 077
backup="${TENNIS_WEB_BACKUP_DIR:?}/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$backup"
docker exec "$TENNIS_WEB_DB_CONTAINER" pg_dump -Fc --no-owner --no-privileges \
  -U tennis_web_builder -d tennis_web_dev > "$backup/tennis_web_dev.dump"
bundle=(tennis_web_dev.dump)
if [[ -n "${TENNIS_WEB_C16_DIR:-}" ]]; then
  tar --dereference -C "$TENNIS_WEB_C16_DIR" -cf "$backup/c16.tar" .
  bundle+=(c16.tar)
fi
if [[ -n "${TENNIS_WEB_MEDIA_ROOT:-}" ]]; then
  tar -C "$TENNIS_WEB_MEDIA_ROOT" -cf "$backup/media.tar" .
  bundle+=(media.tar)
fi
(cd "$backup" && sha256sum "${bundle[@]}" > SHA256SUMS)
```

復旧時はチェックサムを照合し、分離した空のPostgreSQL 17コンテナとボリュームへロードします。`TENNIS_WEB_DB_CONTAINER` と各接続URLは復旧先を指定します。

```bash
(cd "$backup" && sha256sum -c SHA256SUMS)
docker exec -i "$TENNIS_WEB_DB_CONTAINER" pg_restore --exit-on-error \
  --no-owner --no-privileges -U tennis_web_builder -d tennis_web_dev < "$backup/tennis_web_dev.dump"
docker exec -i "$TENNIS_WEB_DB_CONTAINER" psql -X -v ON_ERROR_STOP=1 \
  -U tennis_web_builder -d tennis_web_dev < src/tennis_web/deployment/init-reader.sql
```

`c16.tar` と `media.tar` があれば、設定した空のディレクトリにそれぞれ `tar -xf … -C …` で戻します。復旧先の行バージョンで一覧を公開するため、[ローカルAPI](#ローカル-api) の手順で `publish-match-list` を実行します。同じ手順で申請用ロールとパスワードを適用し、APIを起動します。`/healthz`、認証後の試合表示、同意済みポイントの映像を復旧先で確認します。

## 試合の全セルの照合

同じ DB に strict と最善推定がある場合は、照合する集計の `statistics.json` があるディレクトリを `OUT` に指定します。`verify_match` は帳票の `estimation_mode` を使って DB の世代を選び、入力を読み直し、試合詳細と各分析の全ページを取得します。別モードへの切り替えや世代の不一致を検出すると照合を停止します。`estimation_mode` を持たない v19 の帳票は strict として扱います。

ローカル API の環境変数、`TENNIS_WEB_C16_DIR`、構築時の `OUT` と `MATCH_DIRECTORY` を指定します。対象試合を閲覧できる承認済みアカウントの `ACCOUNT_ID` と、同アカウントの有効な `SESSION_ID` を使います。管理ロールで `tennis_web.sessions` と `tennis_web.accounts` を `google_sub` で結合して、`sessions.id` を確認できます。点をクリップ ID で照合するため、対象試合のメディア同意が記録されたアカウントを使います。

FastAPI のテストクライアントで、種類別・エリア別を含む全指標セル、点ごとの勝者・スコア・終了原因と根拠、失点内訳を `metrics generate` の出力と比較します。ショット API のページングと条件を照合し、返せた軌道と欠測理由を数えます。勝者と終了原因は固定入力から得た sequence 評価の参照とも照合します。位置の検証は集計結果と同じディレクトリの `positioning.json` を読み、`/positions` の全ページの世代、行、欠測理由を保存済みデータと比較します。

```bash
TENNIS_WEB_VERIFY_TOKEN="$(
  cd src/tennis_web/frontend
  npm exec -- tsx -e '
    import { signServerToken } from "./src/lib/auth/token";
    process.stdout.write(signServerToken(
      { aud: "tennis-web-api", sub: process.argv[1], sid: process.argv[2] },
      process.env.TENNIS_WEB_API_SECRET ?? "",
    ));
  ' "$ACCOUNT_ID" "$SESSION_ID"
)" .venv/bin/python -m scripts.tennis_web.verify_match "$OUT/statistics.json" --match-directory "$MATCH_DIRECTORY"
```

照合結果の `shot_analysis` に、ショット種類・打点エリア別の件数、軌道の件数、条件付きセルの照合数が出ます。失点の内訳は勝者と高信頼度の終了原因がそろった点が対象です。採点台帳とレビュー済み終了ラベルをもとに、採用する点と保留する点を照合します。保留した点の理由は `terminal_cause_holds`、サーバー選手の根拠の確認結果は `server_players` と `server_player_holds` に出ます。 局面別の位置と理由別の欠測数は `OUT/positioning.json` に記録します。

`serve_analysis` はサーブと保存済み試行を打球IDで照合し、軌道がある件数と欠測理由を記録します。`position_analysis` は局面別の位置の件数を記録し、`position_point_end_slots` は確定勝敗別に終点の候補数、分母、欠測数を記録します。

## Vercel

| 項目 | 値 |
|---|---|
| Project Name | `tennis-web` |
| Root Directory | `src/tennis_web/frontend` |
| Framework Preset | Next.js（Install / Build / Output は自動設定のまま） |
| Node.js | 24.x |
| パッケージマネージャー | npm（`package-lock.json`） |

### Git 連携の自動デプロイ

[frontend](../frontend/vercel.json) と [site](../site/vercel.json) の [`git.deploymentEnabled`](https://vercel.com/docs/project-configuration/git-configuration#gitdeploymentenabled) で、公開元の `codex/tennis-web-public-policies` だけに自動デプロイを許可します。公開元を切り替えるときは、両プロジェクトの本番ブランチと両ファイルの許可ブランチを同時に更新します。

両プロジェクトでシステム環境変数を有効にし、[Ignored Build Step](https://vercel.com/docs/project-configuration/project-settings#ignored-build-step) の Custom に次のコマンドを設定します。`tennis-lab-home` の Root Directory は `src/tennis_web/site` です。

```sh
[ "$VERCEL_ENV" = production ] || exit 0; b=$VERCEL_GIT_PREVIOUS_SHA; [ -n "$b" ] || exit 1; git cat-file -e "$b" || git fetch --depth=1 --no-tags --filter=blob:none https://github.com/Motoki0705/tennis-lab "$b" || exit 0; git diff --quiet "$b" HEAD -- ../
```

各アプリの Root Directory から見た `../`（`src/tennis_web/` 全体）を前回の公開成功時と比較します。非本番と、Web に差分がない本番は中止します。前回の成功 SHA がない初回はビルドします。浅いクローンに前回のコミットがない場合は、公開リポジトリから比較用の履歴を取得します。取得失敗時はビルドを中止するため、ログで Git のエラーを確認し、復旧後に再デプロイしてください。設定ファイルを含まない古いブランチや本番ブランチでは、このコマンドで中止してもデプロイ枠を消費します。

### 環境変数

必要な設定値を Preview・Production の対象環境、またはローカルの `.env.local` に設定します。Git には名前だけを記録し、`NEXT_PUBLIC_` は付けません。

| 名前 | 用途 | 設定先 |
|---|---|---|
| `TENNIS_WEB_DATA_SOURCE` | 読み先。合成デモは `demo`、API 接続は `api` | frontend ビルド時・実行時。ローカル・Preview・Production |
| `TENNIS_WEB_AUTH_MODE` | `required` は Google 認証必須。`open-demo` は合成デモのみで使用可 | frontend ビルド時・実行時。ローカル・Preview・Production |
| `AUTH_GOOGLE_ID` | Google の OAuth クライアント ID | `required` の frontend 実行時。ローカル・Preview・Production |
| `AUTH_GOOGLE_SECRET` | Google の OAuth クライアントの秘密 | `required` の frontend 実行時。ローカル・Preview・Production |
| `AUTH_SECRET` | Auth.js がセッションを暗号化する秘密 | `required` の frontend 実行時。ローカル・Preview・Production |
| `AUTH_URL` | frontend のオリジン。Google に登録するコールバック URI の基点 | `required` の frontend 実行時。ローカル・認証を有効にする Preview・Production |
| `TENNIS_WEB_API_ORIGIN` | Next.js から FastAPI へ接続するオリジン | `required` の frontend 実行時。ローカル・Preview・Production |
| `TENNIS_WEB_API_SECRET` | 短期トークンの共有秘密。32 バイト以上 | Next.js と対応する FastAPI の実行時で同じ値。ローカル・接続先がある Preview・Production |
| `TENNIS_WEB_TUNNEL_CLIENT_ID` / `TENNIS_WEB_TUNNEL_CLIENT_SECRET` | Cloudflare Access のサービス認証を使う場合の資格情報。両方指定 | Preview・Production の Next.js 実行時 |
| `TENNIS_WEB_DATABASE_URL` | analytics と Web を読む専用ロールの接続 URL | ローカルの FastAPI |
| `TENNIS_WEB_REQUEST_DATABASE_URL` | Web の申請を記録しセッションを発行・失効する専用ロールの接続 URL | ローカルの FastAPI |
| `TENNIS_WEB_ADMIN_DATABASE_URL` | Web の migration・承認・対応付け・同意用の管理ロール接続 URL | ローカルの管理 CLI |
| `TENNIS_WEB_C16_DIR` | SHA-256 で登録した C16 観測ファイルのディレクトリ | ローカルの FastAPI。C16 の観測を使うとき指定 |
| `TENNIS_WEB_MEDIA_ROOT` | 登録済みポイント映像のディレクトリ | ローカルの FastAPI |
| `TENNIS_WEB_MEDIA_ORIGIN` | ブラウザが映像を取得するオリジン。ローカルはHTTPループバック、公開時はHTTPS | ローカルの FastAPI |
| `TENNIS_WEB_MEDIA_SECRET` | 再生URLを署名・検証する秘密。32バイト以上 | ローカルの FastAPI |

OAuth を有効にする Preview と Production では、使う各オリジンの `/api/auth/callback/google` を Google の承認済みリダイレクト URI に追加します。Web 用 PostgreSQL の接続情報はローカル側に設定します。

### 初回の確認

- `demo` と `open-demo` を設定したときの入口は `/matches`。左のサイドバーに合成データの試合が並ぶ。
- `/matches/demo-001`（試合ページ）で選手の選択と切り替え、`/matches/demo-001?point=demo-001-p5`（ポイントの引き出し）を確認する。

### 公開ドメイン取得後の HTTPS トンネル

Cloudflare Tunnel を使う場合、取得済みドメインにAPI用と映像用のサブドメインを用意します。Next.jsが呼ぶAPIホストをCloudflare AccessのSelf-hostedアプリとして保護し、Vercelのサービス用トークンを許可するService Authポリシーを作成します。Next.jsにはAPIホストを `TENNIS_WEB_API_ORIGIN` として設定します。映像ホストは署名付き配信パスだけを振り分け、FastAPIで視聴者のセッションと署名を確認します。両ホストでキャッシュをバイパスし、映像ホストの `Range` ヘッダーをFastAPIに転送します。 [Cloudflare Tunnel の設定](https://developers.cloudflare.com/tunnel/features/locally-managed-tunnels/configuration-file/) · [Access サービストークン](https://developers.cloudflare.com/cloudflare-one/access-controls/service-credentials/service-tokens/)

`cloudflared` の設定には次の ingress を使えます。`example.test`、チーム名、AUDタグは取得した環境の値に置き換えます。

```yaml
ingress:
  - hostname: api.example.test
    path: '^/(healthz|v0/.*)$'
    service: http://127.0.0.1:8000
    originRequest:
      access:
        required: true
        teamName: YOUR_TEAM
        audTag: [YOUR_ACCESS_APPLICATION_AUD]
  - hostname: media.example.test
    path: '^/media/v0/matches/m-[0-9]+/points/p-[0-9]+/video$'
    service: http://127.0.0.1:8000
  - service: http_status:404
```

`cloudflared tunnel ingress validate` と `cloudflared tunnel ingress rule` で各ホストの `/healthz`、`/v0/matches` と映像パスの振り分けを確認します。各ホストを `cloudflared tunnel route dns <トンネル名> <ホスト名>` で関連付け、`cloudflared tunnel run <トンネル名>` で起動します。API 側の `TENNIS_WEB_MEDIA_ORIGIN` は映像用の `https://` オリジンに設定します。停止はトンネル、API、DBの順に行います。 [Access JWTの検証設定](https://developers.cloudflare.com/tunnel/reference/origin-parameters/#access)

自動プレビューは無効です。以下の確認には、対象のコミットから Vercel 管理画面で手動作成した Preview を使います。

Previewで、サービス認証付きの `GET https://api.<取得ドメイン>/healthz` に `200` が返ることと、サービス認証なしでは拒否されることを確認します。承認済みログインでPreviewの `/api/access/check` が `204` を返したら、試合ページとポイント映像を確認します。映像のホスト名と応答コード、APIを停止したときの再試行表示を記録します。公開ドメインでの実接続と Vercel Preview の確認はドメイン取得後に行います。
