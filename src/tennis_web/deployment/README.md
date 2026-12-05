# Tennis Web deployment

## 開発用 PostgreSQL 17

リポジトリルートで Docker Compose、`jq`、`/usr/bin/time`、`uv.lock` で同期した `.venv` を使います。FastAPI、uvicorn、SQLAlchemy、psycopg、Alembic は既存の依存に含まれています。共有 `.venv` で不足する場合は、`uv pip install --target` で同じ版を作業用ディレクトリに置き、`PYTHONPATH` に追加できます。

`DATA_ROOT` に `tennis_multiview/processed/meiji_4cam` を含むディレクトリを指定します。そこに V6 リリースと `multiview-v6-identity` の `match_default` リンクが必要です。`C16_PLAYER` には固定の `match-default.json` を指定します。入力の準備は [選手候補の再現手順](../../../knowledge/runs/run-meiji-v6-player-observations/README.md#再現) にあります。

```bash
export DATA_ROOT="$PWD/data"
export C16_PLAYER="$PWD/outputs/meiji-v6-player-observations/match-default.json"
export OUT="$PWD/outputs/tennis-web-v6"
bash src/tennis_web/deployment/build-v6.sh
```

[Compose](compose.yaml) は `tennis-web-dev` プロジェクトのコンテナと `tennis-web-dev_pgdata` ボリュームを使い、`127.0.0.1:55438` にだけ公開します。ポートを変える場合は `TENNIS_WEB_DB_PORT` を指定してください。固定の接続ユーザーとパスワードはこのローカル開発 DB 用です。

構築スクリプトは DB、読み取りロール、所有チームを用意し、[V6 の再現スクリプト](../../../knowledge/runs/run-i3392-match-sequence-analytics/repro.sh) の `build` を呼びます。取り込みは manifest `24d1c297…`、C16 選手候補、`match_default` リンクを照合し、`--sequence-rules legacy` を明示します。hitter、geometry、identity、`metrics generate` まで実行し、`OUT` に各段階の JSON と所要秒数を保存します。2 回目以降も同じ入力の再現に同じ DB を使えます。`docker compose -f src/tennis_web/deployment/compose.yaml down` で停止するとボリュームは残ります。

ローカル実測は PostgreSQL 17.12、Alembic `0009`、69 クリップ（train 47、val 11、test 11）、32 指標・1,646 スナップショットでした。構築は 299 秒、うち `metrics generate` は 15.64 秒でした。既存 5 コンテナの ID・開始時刻・状態・マウントは実行前後で一致し、接続先は Web 専用 DB だけでした。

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

`TENNIS_WEB_DATABASE_URL`、`TENNIS_WEB_C16_DIR`、構築時の `OUT` を指定して、`metrics generate` の JSON と API 応答を比較します。照合には FastAPI のテストクライアントを使います。

```bash
.venv/bin/python -m scripts.tennis_web.verify_v6 "$OUT/statistics.json"
```

ローカルで 1,646 / 1,646 セルが一致しました。参考 352、範囲 360、算出不可 934 です。V6 は 322 打球のうち C16 を根拠に 315 打球のエンドを解決し、313 打点と 222 着地点を返しました。打点が `null` の 9 打球は、開始サーブのエンド観測が欠測した `clip_035` の 7 打球と、計測座標が欠測した 2 打球です。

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
