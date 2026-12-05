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
npm run build:demo
```

Node.js 24、npm（`package-lock.json` をコミットしている）。

## データの読み先

`TENNIS_WEB_DATA_SOURCE` で明示する。未設定や不明な値ではサーバーが停止し、デモと実データを取り違えない。

| 値 | 読み先 |
|---|---|
| `demo` | [合成デモデータ](src/lib/demo/generate.ts)。実在の選手・試合を含まない |
| `api` | backendのAPI（未実装。選ぶとエラーになる） |

デモ生成器はbackendの役割を代行し、指標と「見えたこと」も契約の形で返す。画面側は統計を計算しない。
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
