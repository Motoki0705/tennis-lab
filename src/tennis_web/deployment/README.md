# Tennis Web deployment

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

ローカルFastAPIの起動、HTTPSトンネル（ドメインは取得後に決める）、Googleアカウントによる招待制の認証、実データ接続と本番公開の条件は、backend・認証の実装と一緒にここへ追記する。秘密の値はGitに置かない。
