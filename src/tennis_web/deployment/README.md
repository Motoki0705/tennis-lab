# Tennis Web deployment

## 開発用 PostgreSQL 17

リポジトリルートで Docker Compose、`jq`、`/usr/bin/time`、`uv.lock` で同期した `.venv` を使います。FastAPI、uvicorn、SQLAlchemy、psycopg、Alembic は既存の依存に含まれています。共有 `.venv` で不足する場合は、`uv pip install --target` で同じ版を作業用ディレクトリに置き、`PYTHONPATH` に追加できます。

`DATA_ROOT` に `tennis_multiview/processed/meiji_4cam` を含むディレクトリを指定します。V6 リリース、`multiview-v6-identity` の `match_default` リンク、`projects.json`、`point_outcome_gt/terminal_cause_gt.v2.json` と `observations_v1/serves.tsv` が必要です。`C16_PLAYER` には固定の `match-default.json` を指定します。 [選手候補の再現手順](../../../knowledge/runs/run-meiji-v6-player-observations/README.md#再現) · [終了原因 GT v2](../../../knowledge/runs/run-i3494-terminal-cause-gt-v2/README.md)

```bash
export DATA_ROOT="$PWD/data"
export C16_PLAYER="$PWD/outputs/meiji-v6-player-observations/match-default.json"
export OUT="$PWD/outputs/tennis-web-v6"
bash src/tennis_web/deployment/build-v6.sh
```

[Compose](compose.yaml) の既定は `tennis-web-dev` プロジェクトと `127.0.0.1:55438` です。旧版の DB がある場合は `TENNIS_WEB_DB_PROJECT=tennis-web-dev-reviewed` と空いている `TENNIS_WEB_DB_PORT`（例 `55439`）を同じコマンドの実行前に指定すると、専用の空ボリュームで構築できます。固定の接続ユーザーとパスワードはこのローカル開発 DB 用です。

構築では analytics の Alembic `0010` を適用し、manifest `24d1c297…`、C16 候補、`match_default` リンクを照合して `bounded_single_point` を取り込みます。hitter、geometry、identity の後、`outcome-gt store` が点と採点台帳を照合します。`metrics generate` は `reviewed_sequence` を指定し、終了原因には GT v2 の `human_reviewed,human_corrected` から `high` を採ります。勝者は同じ点に照合した台帳の確定値です。 [analytics の入力契約](../../tennis_scene/analytics/README.md#bind-reviewed-outcomes-to-a-bounded-sequence)

`OUT` に各段階の JSON、所要秒数、実行時の Git HEAD を保存します。固定の条件で同じ DB を再利用できます。停止時は構築時と同じプロジェクトを `docker compose --project-name "${TENNIS_WEB_DB_PROJECT:-tennis-web-dev}" -f src/tennis_web/deployment/compose.yaml down` で指定します。ボリュームは次回の起動に使えます。

## ローカル API

```bash
export TENNIS_WEB_DATABASE_URL="postgresql+psycopg://tennis_web_reader:tennis_web_reader@127.0.0.1:${TENNIS_WEB_DB_PORT:-55438}/tennis_web_dev"
export TENNIS_WEB_C16_DIR="$OUT/c16"
mkdir -p "$TENNIS_WEB_C16_DIR"
c16_digest=$(sha256sum "${C16_PLAYER:?構築時と同じ観測ファイルを指定してください}" | cut -d ' ' -f1)
ln -s "$(realpath "$C16_PLAYER")" "$TENNIS_WEB_C16_DIR/$c16_digest.json"
.venv/bin/python -m uvicorn src.tennis_web.backend.app:app --host 127.0.0.1 --port 8000
```

`TENNIS_WEB_C16_DIR` には `<SHA-256>.json` の名前で観測ファイルを登録できます。API は起動時に各ファイルをファイル名の SHA-256 と照合し、不一致なら起動に失敗します。ディレクトリの指定は任意です。試合の入力 SHA-256 が未登録の場合も試合概要と詳細は取得でき、打点と着地点は `null` になります。

`GET /healthz` で DB 接続、`GET /v0/matches` で試合 ID を確認できます。エンドポイントと値の意味は [backend README](../backend/README.md) にあります。

## V6 全セルの照合

`TENNIS_WEB_DATABASE_URL`、`TENNIS_WEB_C16_DIR`、構築時の `OUT` と `DATA_ROOT` を指定します。FastAPI のテストクライアントで全指標セル、点ごとの勝者・得点後スコア・終了原因とその根拠、失点内訳を `metrics generate` 出力と照合します。採用した勝者と終了原因は、固定データを使う sequence 評価側の参照とも照合します。

```bash
.venv/bin/python -m scripts.tennis_web.verify_v6 "$OUT/statistics.json" --data-root "$DATA_ROOT"
```

固定入力の照合では 1,646 セル、勝者69点、終了原因26点が一致しました。失点の内訳は勝者と高信頼度の終了原因がそろった26点が対象です。採点台帳と GT v2 の確認をもとに、採用する点と保留する点を照合します。保留した43点の理由は `terminal_cause_holds`、サーバー選手の根拠の確認結果は `server_players` と `server_player_holds` に出ます。

## Vercel（プロトタイプ）

| 項目 | 値 |
|---|---|
| Project Name | `tennis-web` |
| Root Directory | `src/tennis_web/frontend` |
| Framework Preset | Next.js（Install / Build / Output は自動設定のまま） |
| Node.js | 24.x |
| パッケージマネージャー | npm（`package-lock.json`） |

### 環境変数

| 名前 | 用途 | 段階 | 設定先 | 公開 |
|---|---|---|---|---|
| `TENNIS_WEB_DATA_SOURCE` | 読み先。プロトタイプでは `demo` | ビルド時・実行時 | Preview・Production | サーバー専用（`NEXT_PUBLIC_` を付けない） |

### 初回の確認

- デモの入口は `/matches`。合成データだけを表示し、実選手データを含まない。
- `/matches/demo-001`（まとめ）、`/matches/demo-001/court`（コート分析）、`/matches/demo-001/points`（ポイントと映像）を確認する。

## 今後の項目

HTTPS トンネル、Google アカウントによる招待制の認証、実データ接続と本番公開の条件は、関連機能の実装後に追記します。運用用の秘密は Git 管理外で設定します。
