# Tennis Web deployment

## 開発用 PostgreSQL 17

リポジトリルートで Docker、`jq`、`/usr/bin/time`、`uv.lock` で同期した `.venv` を使います。FastAPI、uvicorn、SQLAlchemy、psycopg、Alembic は既存の依存に含まれています。共有 `.venv` で不足する場合は、`uv pip install --target` で同じ版を作業用ディレクトリに置き、`PYTHONPATH` に追加できます。

`DATA_ROOT` に `tennis_multiview/processed/meiji_4cam` を含むディレクトリを指定します。V6 リリース、`multiview-v6-identity` の `match_default` リンク、`tennis_multiview/matches/match_001/` の人手注釈と、試合内の `ai_annotation/ball_events/`・`human_annotation/point_outcome_review.json` が必要です。`C16_PLAYER` には固定の `match-default.json` を指定します。 [選手候補の再現手順](../../../knowledge/runs/run-meiji-v6-player-observations/README.md#再現) · [終了原因 GT v2](../../../knowledge/runs/run-i3494-terminal-cause-gt-v2/README.md)

```bash
export DATA_ROOT="$PWD/data"
export C16_PLAYER="$PWD/outputs/meiji-v6-player-observations/match-default.json"
export OUT="$PWD/outputs/tennis-web-v6"
export TENNIS_WEB_DB_CONTAINER=tennis-web-v6-local
export TENNIS_WEB_DB_OWNER=local-dev
export TENNIS_WEB_DB_VOLUME="${TENNIS_WEB_DB_CONTAINER}-pgdata"
export TENNIS_WEB_DB_PORT=55611
owner_label="org.tennis-lab.tennis-web.v6-owner=$TENNIS_WEB_DB_OWNER"
docker volume create --label "$owner_label" "$TENNIS_WEB_DB_VOLUME"
docker run --detach --rm --name "$TENNIS_WEB_DB_CONTAINER" --network bridge \
  --label "$owner_label" --publish "127.0.0.1:$TENNIS_WEB_DB_PORT:5432" \
  --mount "type=volume,source=$TENNIS_WEB_DB_VOLUME,target=/var/lib/postgresql/data" \
  --env POSTGRES_DB=tennis_web_dev --env POSTGRES_USER=tennis_web_builder \
  --env POSTGRES_PASSWORD=tennis_web_builder postgres:17
```

担当ごとに名前、所有者ラベル、専用ボリューム、空いているポートを選びます。初期化前に、コンテナ名、コンテナとボリュームの所有者ラベル、マウント、公開ポート、接続先のクラスタを照合します。共有の `tennis-web-dev` と研究用の `tennis-lab-3523-pg` は拒否します。

同じ入力の監査済み方針を再利用する場合は、`V6_FACT_POLICY` にそのファイルを指定し、`bash src/tennis_web/deployment/build-v6.sh` を実行します。新しい入力の方針は下記の手順で作ります。`--prepare` は専用DBに監査用の入力まで保存します。別の参照用GTスコープのURLとIDを `FACTS_REFERENCE_DATABASE_URL`、`V6_REFERENCE_MATCH_CONTEXT` に設定してください。 [V6の独立参照を使う監査](../../../knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/README.md#再現)

```bash
bash src/tennis_web/deployment/build-v6.sh --prepare
export DATABASE_URL="postgresql+psycopg://tennis_web_builder:tennis_web_builder@127.0.0.1:$TENNIS_WEB_DB_PORT/tennis_web_dev"
export V6_FACT_POLICY="$OUT/reviewed_sequence-policy.json"
.venv/bin/python -m src.tennis_scene.analytics facts audit \
  --statistics-mode reviewed_sequence \
  --owner-team "$(jq -er .owner_team_id "$OUT/prepared-scope.json")" \
  --match-context "$(jq -er .match_context_id "$OUT/prepared-scope.json")" \
  --reference-match-context "${V6_REFERENCE_MATCH_CONTEXT:?Set the pinned GT context ID}" \
  --benchmark "$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6" \
  --manifest-sha256 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955 \
  --data-root "$DATA_ROOT" \
  --terminal-gt-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654 \
  --hitter-reference knowledge/runs/run-i3276-meiji-v6-analytics/hitter-reference-v6.csv \
  --hitter-reference-sha256 6d43d84a77379d11b8d890b3ea310c12a0163dd0c035fc6e931a56345891acd2 \
  > "$OUT/reviewed_sequence-audit.json"
.venv/bin/python -m src.tennis_scene.analytics facts policy derive \
  --audit "$OUT/reviewed_sequence-audit.json" --output "$V6_FACT_POLICY"
bash src/tennis_web/deployment/build-v6.sh
```

標準構築は指定した方針の統計モードと入力の来歴を検査し、生成結果の方針 SHA-256 を照合します。

構築では analytics の Alembic を `head` まで適用し、manifest `24d1c297…`、C16 候補、`match_default` リンクを照合して `bounded_single_point` を取り込みます。hitter、geometry、identity の後、`outcome-gt store` が点と採点台帳を照合します。`positioning` が4選手の局面別サンプルを保存し、`metrics generate` は `reviewed_sequence` を指定し、終了原因には GT v2 の `human_reviewed,human_corrected` から `high` を採ります。勝者は同じ点に照合した台帳の確定値です。 [analytics の入力契約](../../tennis_scene/analytics/README.md#bind-reviewed-outcomes-to-a-bounded-sequence)

`OUT` に各段階の JSON、所要秒数、実行時の Git HEAD を保存します。構築条件はサーブ打点360行、サーブ以外の打点944行、終点276行と、ゾーン割合108セル（ペア36、選手72）です。固定の条件で同じ DB を再利用できます。専用DBを停止するときは `docker stop "$TENNIS_WEB_DB_CONTAINER"` を使います。ボリュームは次回の起動に使えます。

## ローカル API

最初に [backend 用の環境変数](.env.example) を `.env.local` にコピーし、後述の表に沿って値を設定します。各接続 URL に上記の専用ポートを指定します。管理用 URL は `tennis_web_builder`、読み取り用 URL は `tennis_web_reader`、申請用 URL はこの手順で用意する `tennis_web_requester` を使います。V6 の座標を確認する場合は、API の起動前に [C16 の観測ファイル](#c16-観測ファイルの登録) を登録します。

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

構築時の `OUT` と `C16_PLAYER` を使い、一覧の公開と API の起動の前に観測ファイルを登録します。

```bash
export TENNIS_WEB_C16_DIR="$OUT/c16"
mkdir -p "$TENNIS_WEB_C16_DIR"
c16_digest=$(sha256sum "${C16_PLAYER:?構築時と同じ観測ファイルを指定してください}" | cut -d ' ' -f1)
ln -s "$(realpath "$C16_PLAYER")" "$TENNIS_WEB_C16_DIR/$c16_digest.json"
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

配信を許可できるポイントごとのMP4を、Git管理外の `TENNIS_WEB_MEDIA_ROOT/m-<試合ID>/p-<ポイントID>.mp4` に置きます。`/matches/m-…/points?point=p-…` が指す試合とポイントのIDを使います。管理用DBでは `points.clip_id` から `clips.id` を引き、`clips.clip_id` で元映像を確認できます。V6で1クリップに対象の1ポイントだけが収録されている場合は、リリースの `videos/<video>/clips/<clip>/media/cam0.mp4` をコピーできます。複数ポイントを含む素材は許可したポイントの範囲を切り出します。ブラウザで再生できるH.264のMP4を使います。

```bash
# MATCH_ID、POINT_ID は数字。POINT_MP4 は確認したローカル映像の絶対パス。
install -d -m 700 "$TENNIS_WEB_MEDIA_ROOT/m-$MATCH_ID"
install -m 600 "$POINT_MP4" "$TENNIS_WEB_MEDIA_ROOT/m-$MATCH_ID/p-$POINT_ID.mp4"
```

backendの `.env.local` で `TENNIS_WEB_MEDIA_ROOT`、`TENNIS_WEB_MEDIA_ORIGIN=http://127.0.0.1:8000`、`TENNIS_WEB_MEDIA_SECRET` を設定してAPIを起動します。`TENNIS_WEB_MEDIA_SECRET` はAPI署名とは別に `openssl rand -hex 32` などで生成します。映像配信を使わない場合は3変数の設定を省きます。映像用ディレクトリはAPIの実行ユーザーだけが読めるようにし、配信ファイルは通常ファイルとして配置します。DBを新しく取り込んでIDを振り直した場合は、映像と新しい試合・ポイントIDの対応を確認してから配置します。

### ローカルの表示確認と停止

1. ログイン済みのブラウザで `/matches` からV6の試合を開き、まとめと「コート分析」を確認します。
2. まとめの「試合の流れ」でポイントを選び、「映像を読み込む」を押します。開発者ツールのNetworkで、発行の応答はfrontendの `/api/matches/.../media`、映像の `200` または `206` は配信元の `/media/v0/.../video` から返ることを確認します。URLのクエリを除いて記録します。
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

## V6 全セルの照合

ローカル API の環境変数、`TENNIS_WEB_C16_DIR`、構築時の `OUT` と `DATA_ROOT` を指定します。V6 のみを閲覧できる承認済みアカウントの `ACCOUNT_ID` と、同アカウントの有効な `SESSION_ID` を使います。管理ロールで `tennis_web.sessions` と `tennis_web.accounts` を `google_sub` で結合して、`sessions.id` を確認できます。点をクリップ ID で照合するため、V6 のメディア同意が記録されたアカウントを使います。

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
)" .venv/bin/python -m scripts.tennis_web.verify_v6 "$OUT/statistics.json" --data-root "$DATA_ROOT"
```

照合結果の `shot_analysis` に、ショット種類・打点エリア別の件数、軌道の件数、条件付きセルの照合数が出ます。失点の内訳は勝者と高信頼度の終了原因がそろった点が対象です。採点台帳と GT v2 の確認をもとに、採用する点と保留する点を照合します。保留した点の理由は `terminal_cause_holds`、サーバー選手の根拠の確認結果は `server_players` と `server_player_holds` に出ます。 局面別の位置と理由別の欠測数は `OUT/positioning.json` に記録します。

`serve_analysis` では、サーブ API の94行を保存試行と打球 ID で照合します。軌道91件と、打点座標の欠測2件・連続サンプル不足1件の一致が成功条件です。

`position_analysis` は位置の1,580行と局面別件数、`position_point_end_slots` は確定勝敗別の終点の候補数・分母・欠測数を記録します。試合詳細には全36セルのゾーン割合が必要です。

## Vercel

| 項目 | 値 |
|---|---|
| Project Name | `tennis-web` |
| Root Directory | `src/tennis_web/frontend` |
| Framework Preset | Next.js（Install / Build / Output は自動設定のまま） |
| Node.js | 24.x |
| パッケージマネージャー | npm（`package-lock.json`） |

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
- `/matches/demo-001`（まとめ）、`/matches/demo-001/court`（コート分析）、`/matches/demo-001/points`（ポイントと映像）を確認する。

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

Previewで、サービス認証付きの `GET https://api.<取得ドメイン>/healthz` に `200` が返ることと、サービス認証なしでは拒否されることを確認します。承認済みログインでPreviewの `/api/access/check` が `204` を返したら、まとめ・コート分析・ポイント映像を確認します。映像のホスト名と応答コード、APIを停止したときの再試行表示を記録します。公開ドメインでの実接続と Vercel Preview の確認はドメイン取得後に行います。
