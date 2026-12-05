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

### 招待制のブラウザ検証

[ローカル Web 開発用 DB](../deployment/README.md#開発用-postgresql-17) を準備し、`TENNIS_WEB_BROWSER_DATABASE_URL` にその管理用 URL、`TENNIS_WEB_BROWSER_MATCH_ID` に V6 の集計がある `match_contexts.id` を指定します。`src/tennis_web/frontend` で以下を実行します。試験用 FastAPI が同じ DB の一時 Web スキーマを使い、終了時に削除します。Google OAuth の代わりに試験用セッションを使い、申請・別プロセスの管理 CLI による承認と停止・履歴遷移・ログアウトを確認します。

```bash
TENNIS_WEB_DATA_SOURCE=api TENNIS_WEB_AUTH_MODE=required npm run build
npm run test:e2e:auth
```

## データの読み先

`TENNIS_WEB_DATA_SOURCE` と `TENNIS_WEB_AUTH_MODE` をビルド・実行時に指定する。サーバーは起動時に、未設定・不明な値・ビルド時と異なる値なら終了する。

| 値 | 読み先 |
|---|---|
| `demo` | [合成デモデータ](src/lib/demo/generate.ts)。実在の選手・試合を含まない |
| `api` | 招待制で閲覧できる試合を Next.js サーバー経由で取得。認証モードは `required` |

デモを認証なしで閲覧する場合は `TENNIS_WEB_AUTH_MODE=open-demo` を明示する。`*:demo` スクリプトはこの構成を設定する。`demo` でも `required` を指定すると、Google ログイン・アクセス申請・承認を経て合成データを表示する。認証の設定値と申請から閲覧までの操作は [デプロイメント README](../deployment/README.md#google-アカウントで申請して閲覧する) を参照する。

招待制の試合ページは `Cache-Control: no-store` を返す。履歴の戻る・進むで試合内容を先に隠し、承認とセッションを再確認する。確認に成功すれば最新の閲覧範囲でページを読み直し、拒否または確認に失敗した場合はアクセス画面へ移る。開いたままの画面には次の遷移や再取得で停止が反映される。

デモ生成器はbackendの役割を代行し、指標・失点の内訳・「見えたこと」も契約の形で返す。画面側は統計を計算しない。勝敗が推定のポイントは、確定していないものとして範囲・参考値の未確定に数える。
コート分析の深さ・速さの集計は、絞り込んだ打球に対する表示用の集計で、指標の定義ではない。

## 画面の構成

左のサイドバーに、上から「新しい試合」、機能、試合一覧、アカウントを置き、右に選んだ試合の画面を出す。幅 1024px 未満ではサイドバーをメニューボタンで開き、中のリンクを選ぶと閉じる。URL は `/matches`（試合を選ぶ前）と `/matches/[matchId]/...` のまま。

- 新しい試合: 動画から統計を作る入力は未実装のため、押せない状態で「準備中」と示す。
- 機能: [sidebar-features.ts](src/lib/navigation/sidebar-features.ts) の `SIDEBAR_FEATURES` に、ページを実装した機能だけを登録する。対応するページのない登録は単体テストで失敗する。登録がない間は欄を表示しない。機能のページも `AppShell` の画面枠を使い、招待制のデータを表示する場合は閲覧確認（`MatchHistoryGuard` の対象パスと `next.config.ts` の `no-store`）にも加える。
- 試合一覧: 試合日（`playedOn`）の新しい順に月ごとに区切り、開いている試合を強調する。試合日のない試合は最後の「日付不明」にまとめ、取り込み時刻（`importedAt`）の新しい順、同じ時刻なら試合 ID の順に並べ、追加した日を添える。
- アカウント: 表示名とログアウト。`open-demo` ではログインなしのデモと示す。

分析タブは [analysis-tabs.ts](src/lib/navigation/analysis-tabs.ts) の `ANALYSIS_TABS` に1件登録し、`src/app/matches/[matchId]/<segment>/page.tsx` を置いて足す。単体テストが登録とページの対応を確かめる。

### ショット別・エリア別

サーブ以外の打球を、5種類（フォア・バック・フォアボレー・バックボレー・スマッシュ）と打った場所のエリア（`contact_zone.v1` の5区分）で比べる。数値は試合詳細の `shot.*` セル（`condition` は `stroke=…`・`zone=…`・`stroke=…&zone=…`）をそのまま表示し、コート図・分布の点・一覧は `GET /v0/matches/{id}/shots` の行を描く。型は [types.ts](src/lib/contract/types.ts) と `backend/openapi.json` にある。

- `shot.*` の定義が無い世代では「集計がまだ作られていません」と示す。定義があるのに条件のセルが欠ける、`/shots` のページ間で世代・総数がずれる、試合詳細と世代が違う、行の `outcome` が契約に合わない（結果があるのに経路が無いなど）、行とセルが食い違う場合は画面を出さずにエラーにする（[shot-analysis.ts](src/lib/contract/shot-analysis.ts)、[shots.ts](src/lib/data/shots.ts)）。行とセルの照合では、率の `denominator` が結果を数えた行の数、確定・参考の `numerator` がそのミスの行の数と一致することを確かめる。
- 打球の結果は行の `outcome` を使い、ミス率と同じ規則で「ミス・イン・保留」に分ける。`holdReason` が `outcome_dependent_confirmation` の結果（次の打球が続いた、など片方の結果しか確かめられない根拠）は、結果を示したうえで保留に数える。一覧は結果に `outcome.kind` を添え、人が確認した結果（`confirmed`）と自動判定などの参考（`reference`）を見分けられるようにし、判定の経路か結果がない理由を書く。コート図の印・絞り込みも同じ分け方で、`landing.call` は使わない。
- セルの `unresolved` は「保留」と表示する。結果がわからない打球に加え、エリアや打ったペアが決まらず、その条件に入るかわからない打球も含むため、一覧の行数より多くなる。出せない値は理由コードではなく件数（その条件の打球が何本か）で説明する。理由コードには母数から外した集団の名前も並ぶため。
- 打ったペアは行の `hitter.side`（集計と `side` フィルタが使う打球ごとの帰属）で分ける。`null` の打球はどちらのペアにも入れず、件数を示す。
- 種類がわからない打球とセンターボレーは種類別の母数に入れず、件数を示す。エリア別には入れる。エリアがわからない打球は理由別の件数を示す。
- 結果を数えた打球が10本未満の率に「少数」を付け、差を言い切らない。絞り込みは表示用で、率は変えない。
- 軌道は `ShotTrajectory` の連続区間を上から見た線で描き、欠測をまたいで結ばない。3D表示は #3613 の部品が入ったら置き換える。
- 一覧の映像リンクは `/points?point=…&shot=…` で、ポイント画面がその打球を選んだ状態で開く。

## 構成

| 場所 | 内容 |
|---|---|
| `src/app/matches/` | サイドバー付きの画面枠、試合を選ぶ前の表示、試合ごとの「まとめ」「コート分析」「ショット別」「エリア別」「ポイントと映像」 |
| `src/app/(account)/` | ログインとアクセス状況（サイドバーなし） |
| `src/lib/navigation/` | サイドバーの機能と分析タブの登録、試合一覧の並び |
| `src/lib/contract/` | API契約の型 |
| `src/lib/data/` | 読み先の切り替え（サーバー専用） |
| `src/components/metrics/` | 確定・参考・範囲・出せませんの表示 |
| `src/components/court/` | コート図（メートル座標、ペアAが下・ペアBが上） |
| `src/components/app/` | 画面枠・サイドバー・閲覧確認 |
| `src/components/shots/` | ショット別・エリア別の部品（ミス率と内訳、球速・打点高の分布、軌道とエリアのコート図、打球の一覧と判定の表示） |
| `src/components/controls/` | 選択式の切り替えなど、画面をまたぐ操作部品 |
| `src/components/{summary,points,match}/` | 各画面の部品 |
| `src/components/ui/` | shadcn/uiの生成物 |

配色はペアAが青、ペアBが橙。識別は色に加えてA/Bの文字・形でも示す。動きはOSの「視差効果を減らす」設定に従う。
