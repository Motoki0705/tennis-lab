# Tennis Web frontend

Next.js 16（App Router・Cache Components）、TypeScript、Tailwind CSS 4、shadcn/ui、Recharts、Motion。
`node_modules/next/dist/docs/` に、このバージョンのNext.jsの文書がある（API・規約が旧版と異なる）。

## 起動

```bash
cd src/tennis_web/frontend
npm ci
npm run dev:demo      # http://localhost:3000 をデモデータで起動
npm run typecheck
npm run lint
npm test              # 契約・デモデータ・表示用の判定の単体テスト
npm run build:demo
npm run test:startup  # ビルド済みサーバーが読み先の誤りで起動しないこと
npx playwright install chromium
npm run test:e2e      # 1440px・390pxの画面とスクリーンショット（test-results/）
```

CIは [.github/workflows/tennis-web.yml](../../../.github/workflows/tennis-web.yml) で同じ順に実行し、スクリーンショットを成果物として残す。

Node.js 24、npm（`package-lock.json` をコミットしている）。

## データの読み先

`TENNIS_WEB_DATA_SOURCE` と `TENNIS_WEB_AUTH_MODE` をビルド・実行時に指定する。サーバーは起動時に、未設定・不明な値・ビルド時と異なる値なら終了する。

| 値 | 読み先 |
|---|---|
| `demo` | [合成デモデータ](src/lib/demo/generate.ts)。実在の選手・試合を含まない |
| `api` | 招待制で閲覧できる試合を Next.js サーバー経由で取得。認証モードは `required` |

デモを認証なしで閲覧する場合は `TENNIS_WEB_AUTH_MODE=open-demo` を明示する。`*:demo` スクリプトはこの構成を設定する。`demo` でも `required` を指定すると、Google ログイン・アクセス申請・承認を経て合成データを表示する。認証の設定値と申請から閲覧までの操作は [デプロイメント README](../deployment/README.md#google-アカウントで申請して閲覧する) を参照する。

デモ生成器はbackendの役割を代行し、指標・失点の内訳・「見えたこと」も契約の形で返す。画面側は統計を計算しない。勝敗が推定のポイントは、確定していないものとして範囲・参考値の未確定に数える。
試合まとめのペア比較には、保存済みの試合全体のペア別指標を表示する。片方だけ保存されている場合は欠けている側を「記録されていません」と表示する。
コート分析の深さ・速さの集計は、絞り込んだ打球に対する表示用の集計で、指標の定義ではない。

## 構成

| 場所 | 内容 |
|---|---|
| `src/app/matches/` | 試合一覧、試合ごとの「まとめ」「コート分析」「ポイントと映像」 |
| `src/lib/contract/` | API契約の型 |
| `src/lib/data/` | 読み先の切り替え（サーバー専用） |
| `src/components/metrics/` | 確定・参考・範囲・出せませんの表示 |
| `src/components/court/` | コート図（メートル座標、ペアAが下・ペアBが上） |
| `src/components/{summary,points,match}/` | 各画面の部品 |
| `src/components/ui/` | shadcn/uiの生成物 |

配色はペアAが青、ペアBが橙。識別は色に加えてA/Bの文字・形でも示す。動きはOSの「視差効果を減らす」設定に従う。
