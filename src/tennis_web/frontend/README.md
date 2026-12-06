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
npm run test:e2e      # 1440px・390pxの画面・3D部品（WebGLなしを含む）とスクリーンショット（test-results/）
```

`test:e2e` はビルド済みのサーバー（既定 3539）と、Strict Modeを確かめる開発サーバー（`next dev`、既定 3540。`.next/dev` に書くのでビルドは変わらない）を起動する。ほかのチェックアウトとポートが重なるときは `PLAYWRIGHT_PORT`・`PLAYWRIGHT_DEV_PORT` で変える。

CIは [.github/workflows/tennis-web.yml](../../../.github/workflows/tennis-web.yml) で同じ順に実行し、スクリーンショットを成果物として残す。

Node.js 24、npm（`package-lock.json` をコミットしている）。

### 招待制のブラウザ検証

[ローカル Web 開発用 DB](../deployment/README.md#開発用-postgresql-17) を準備し、`TENNIS_WEB_BROWSER_DATABASE_URL` にその管理用 URL、`TENNIS_WEB_BROWSER_MATCH_ID` に V6 の集計がある `match_contexts.id` を指定します。`src/tennis_web/frontend` で以下を実行します。試験用 FastAPI が同じ DB の一時 Web スキーマを使い、終了時に削除します。Google OAuth の代わりに試験用セッションを使い、申請・別プロセスの管理 CLI による承認と停止・履歴遷移・ログアウトを確認します。

```bash
TENNIS_WEB_DATA_SOURCE=api TENNIS_WEB_AUTH_MODE=required npm run build
npm run test:e2e:auth
```

試験用サーバーの起動定義は [tests/browser-auth/app-servers.ts](tests/browser-auth/app-servers.ts) にあり、公開ホームページのリンク確認（[site](../site/README.md#アプリへのリンク) の `npm run test:e2e:app`）も同じ定義でサーバーを起動します。

実映像まで検証する場合は、まとめからたどれるポイントの映像を登録し、そのディレクトリを `TENNIS_WEB_BROWSER_MEDIA_ROOT` に指定します。まとめ・コート分析・ポイントからの再生と、閲覧範囲や同意に基づく拒否を確認します。停止シナリオでは Next.js が接続するローカルのTCP中継を閉じ、接続拒否時に画面の再試行で復帰することを確認します。実映像とスクリーンショットはローカルに保管します。 [ポイント映像の配置](../deployment/README.md#ポイント映像を配置する)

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

### サーブ分析

試合のタブとサイドバーの現在の試合から `/matches/[matchId]/serve` を開ける。サーブしたペアを選び、デュース／アドと得点／失点の4条件で比べる。カードの主表示は平均球速。詳細を開くと第1・第2の記録本数、コースと打ち方の割合、母数、参考値の区別、保留理由が見える。保存済みセルは第1・第2を合わせた指標で、レットを集計から外す。「記録されたサーブ」からその条件の全試行を、各指標の下から球速・コース・打ち方が該当する試行を開ける。どちらの一覧にも軌道を描けないサーブのポイントへのリンクがある。軌道の絞り込みには `ServeView` の第1・第2切り替えを使う。

`GET /v0/matches/{id}/serves` はページングなしで全件を返す。試合ID・世代・保存済みセルを試合詳細と照合し、行数をセルの候補数と照合する。未確定の値は対応する欠測理由を保持する。指標がない世代では未集計と示し、一部のセルが欠けた応答や世代の不一致はエラーにする。デモも同じ契約で、試合の合成打球から行と指標を生成する。

軌道は4枠または重ね表示で見られ、WebGLが利用できない場合は上から見た図に切り替わる。軌道のクリックや「最初の軌道を選ぶ」ボタンでサーブを選び、`/matches/[matchId]/points?point=…` を開ける。軌道が欠測したサーブは「サーブ一覧」からもポイントを開ける。

### ショット別・エリア別

サーブ以外の打球を、5種類（フォア・バック・フォアボレー・バックボレー・スマッシュ）と打った場所のエリア（`contact_zone.v1` の5区分）で比べる。数値は試合詳細の `shot.*` セル（`condition` は `stroke=…`・`zone=…`・`stroke=…&zone=…`）をそのまま表示し、コート図・分布の点・一覧は `GET /v0/matches/{id}/shots` の行を描く。型は [types.ts](src/lib/contract/types.ts) と `backend/openapi.json` にある。

- `shot.*` の定義が無い世代では「集計がまだ作られていません」と示す。定義があるのに条件のセルが欠ける、`/shots` のページ間で世代・総数がずれる、試合詳細と世代が違う、行の `outcome` が契約に合わない（結果があるのに経路が無いなど）、行とセルが食い違う場合は画面を出さずにエラーにする（[shot-analysis.ts](src/lib/contract/shot-analysis.ts)、[shots.ts](src/lib/data/shots.ts)）。行とセルの照合は、どの種類の値でもセルの `evidence` の `numerator`・`denominator` を使い、ミス率と4つの内訳のそれぞれで、`denominator` が結果を数えた行の数、`numerator` がそのミスの行の数と一致することを確かめる（範囲の値は `numerator` を持たないため）。各セルについても、値が `evidence` から決まるもの（`unresolved` は `unknownCount` と結果に依存する除外の和、範囲の端は `numerator`・`denominator`・除外数から、結果に依存する除外がある率は分母0でも範囲、確定は保留0のときだけ）かを確かめる。結果に依存する除外は理由ごとに、`outcome.holdReason` がその理由の行の数と `excludedByReason` の数が一致し、そのほかの保留は理由ごとに、行の数が `unknownByReason` の数を超えないことを確かめる。5つの率は同じ確認方針の母数なので、`denominator`・`unknownCount`・結果に依存する除外数がミス率と同じことも確かめる。平均は、採用した本数が条件の行の数を超えず、球速の採用は球速を持つ行の数を超えず、保留（`unknownCount`）が条件の行のうち採用しなかった本数を下回らないことを確かめる。座標を出せない行（`team_end_unresolved` など）も平均には入りうるため、採用した本数が図に出せる行の数を超えても止めない。`/shots` の `coverage`（試合全体の打球数・種類別・エリア別・エリアがわからない理由別の件数）も、全ページの行から数えた件数と一致することを確かめる（`checkCoverage`。種類がわからない打球の総数は除外した打球も含むため、理由別の和と比べる）。契約が許さない食い違いのときだけ画面を止める。
- 打球の結果は行の `outcome` を使い、ミス率と同じ規則で「ミス・イン・数えない」に分ける。「数えない」は下の4区分の「範囲に使った」と「保留」を合わせたもの。`holdReason` が結果に依存する除外（`outcome_dependent_confirmation` など、次の打球が続いたなど片方の結果しか確かめられない根拠と、着地点が観測されずミスかどうか決まらない打球）の打球は、結果があれば示したうえで「ミス率では範囲に使う」と添える。一覧は結果に `outcome.kind` を添え、人が確認した結果（`confirmed`）と自動判定などの参考（`reference`）を見分けられるようにし、判定の経路か結果がない理由を書く。コート図の印・絞り込みも同じ分け方で、`landing.call` は使わない。
- 率を比べる場所（種類のカード・エリアの一覧・種類×エリアの行・内訳）は、母数を重ならない4つに分けて示す（`ratePopulation`）:「結果あり N本（ミス n・イン N−n）／範囲に使った k本／保留 h本／所属未確定 u本」。結果あり・ミス・範囲に使った・保留は条件の行の `outcome` から数え、セルの値とは照合だけに使う。範囲に使ったのは `holdReason` が結果に依存する除外（`OUTCOME_DEPENDENT_EXCLUSIONS`）の打球で、範囲の端はこの k本がすべてインか、すべてミスかで決まる。保留は条件の行のうちそのほかに数えなかった打球。所属未確定は条件の行にない打球（エリアや打ったペアが決まらない）で、行からは数えられないため `unknownCount` から保留を引いて求める。0本の区分は書かない。出せない値でも `evidence` の本数を示し、「この条件の打球はありません」は4つとも0本のときだけ書く。範囲の値には「範囲に使ったk本がすべてインならlow%、すべてミスならhigh%」を添え、内訳は結果ありの本数と、同じk本で動くことを示す。内訳の各値には行から数えたその種類のミスの件数と値の種類を添える。値の種類の説明は打球向けの文言（範囲は「範囲に使った」打球の結果しだいで動く幅）を使い、範囲の端はミス率と内訳で分けて書く。ミス率は「どれもミスでなかった場合が下限、すべてミスだった場合が上限」、内訳は「1本もその種類のミスでなかった場合が下限、すべてその種類のミスだった場合が上限」。札の説明（`MISS_RATE_KIND_HELP`・`errorKindHelp`）と凡例の両方に書く。出せない値は理由コードではなく件数で説明する。理由コードには母数から外した集団の名前も並ぶため。
- 球速・打点高の点は図に出せる行を描き、平均（セル）が採用した本数・保留・所属未確定を並べて書く（`meanPopulation`。「点: 測れた12本／平均: 採用9本・保留 4本」）。点と平均は数えるものが違う。契約に行ごとの採用の印がなく、打った瞬間が確かでない打球などは測れていても平均に入らない。逆に、コートの向きが決まらず座標を出せない打球は、打点高を描けなくても平均に入りうる。そのため打点高は「点: 図に出せる9本（座標を出せない打球 1本）／平均: 採用10本」と書く。コート図（着地点の図・詳細のコート）も、座標を出せない打球の本数を図の下に書く。球速・打点高の軸は、比べる条件（両ペア×種類、両ペア×エリア）の描ける行の値とセルの平均の両方が入る範囲にする（`measureDomains`）。平均は図に出せない打球も含むため、点だけで決めると平均の線が軸の外に出る。描く値が軸の外にあれば画面を止める。
- 打ったペアは行の `hitter.side`（集計と `side` フィルタが使う打球ごとの帰属）で分ける。`null` の打球はどちらのペアにも入れず、件数を示す。
- 種類がわからない打球とセンターボレーは種類別の母数に入れず、件数を示す。エリア別には入れる。エリアがわからない打球は理由別の件数を示す。
- 結果を数えた打球が10本未満の率に「少数」を付け、差を言い切らない。絞り込みは表示用で、率は変えない。
- ラジオやボタンの内側にTabの止まる場所を置かない。エリアの一覧（`エリアを選ぶ`）の「少数」と値の種類の札はフォーカスを取らない静的な表示にし、説明は一覧の外（値の種類の凡例と「少数」の注記）に置く。一覧はTab 1回で入り、矢印で選び、次のTabで出る。
- エリア別のコート図では、エリアの選択をコート図（`role="img"`）の外に重ねたHTMLのラジオグループにする。帯の名前がラジオで、矢印キー・Home・Endで選択とフォーカスが一緒に動く。選択は白い札と帯の塗り、キーボードのフォーカスは別色の輪郭で示す。帯のクリックはマウス向けの近道。選択式の切り替え（`Segmented`）も同じ矢印キーの動きを持つ（[segmented.tsx](src/components/controls/segmented.tsx) の `useRovingRadios`）。
- 軌道は `ShotTrajectory` の連続区間を上から見た線で描き、欠測をまたいで結ばない。3D表示は #3613 の部品が入ったら置き換える。
- 一覧の映像リンクは `/points?point=…&shot=…` で、ポイント画面がその打球を選んだ状態で開く。
- デモの `shot.*` セルは [demo/shot-analysis.ts](src/lib/demo/shot-analysis.ts) が打球の事実（記録された結果と経路、S4の着地点、測定値）を作り、mainの規則で `evidence` 付きにする。規則の写しは [demo/analytics-rules.ts](src/lib/demo/analytics-rules.ts) の1か所だけに置く（結果の選び方 `shot_analysis_outcome`、着地点の判定は観測した着地点だけ、打球ごとの母数・保留・除外、`statistics._cell` と `metric_value`）。写しがmainからずれないよう、代表の入出力表 [demo-analytics-rules.json](../tests/demo-analytics-rules.json) を、TSは [demo-analytics-rules.test.ts](tests/demo-analytics-rules.test.ts) で写しに、Pythonは `test_demo_analytics_rules.py` でmainの関数に通す。表は打球の事実（ペア・種類・役割・エリア・確からしさ・記録された結果・着地点・測定値）を入力に、結果の選び方（`outcomes`）、条件への所属（`populations`: 所属・サーブの除外・他ペアや他エリアの除外・種類の除外・保留の理由）、セル（`cells`）を持つ。母数とセルはどちらも同じ入口（TSの `population`／`shotSample`、Pythonの `_shot_population`／`_shot_sample`）から通し、保留や除外を直接与えない。デモのサーブも同じ入口で除外する。デモの打球は試合と同じ乱数から作るため、固定のセルを置かず、画面と同じ照合を通す。一部の打球はコートの向きが決まらない（`team_end_unresolved`）として座標を外し、球速・打点高は平均に残す。

### ポジショニング

試合タブと、サイドバーで開いている試合の「ポジショニング」から `/matches/[matchId]/positions` を開ける。サーブ打点・打球打点・ポイント終了の3局面で、各ペアの選手位置を得点と失点に分けて同じ目盛りで比べる。`PositionView` で点・密度・点と密度を切り替えられ、WebGL が使えない場合は真上から見た図を出す。図の点や「位置を選ぶ」で選択すると、対応する `/matches/[matchId]/points?point=…` を開ける。

- [位置ローダー](src/lib/data/positions.ts) は生成クライアントで `GET /v0/matches/{id}/positions` を最大500行ずつ読み、空ページを含む全ページを試合詳細の集計世代と照合する。[位置契約](src/lib/contract/position-analysis.ts) がページの範囲・件数・重複、座標系、欠測理由を確かめる。対応する集計がない試合は理由を示す。集計が古い場合や世代が食い違う場合は共通の集計更新案内を表示し、契約違反はエラーにする。デモの位置も [合成データ](src/lib/demo/positions.ts) を同じページ契約で読み込む。
- 割合はペア別の `position.zone_share`（定義版2、エリア区分 `player_position_zone.v1`）の保存値を使う。得失点ごとの3エリアを小数点なしの参考値で表示し、算出できない場合は「—」で示す。「集計の内訳」には対象枠数、エリアを判定できた枠数、理由別の保留数がある。打点の時刻に幅がありエリアが確定しない位置は、図に描けても割合の分母には入らない。分布の「表示の内訳」を開くと、描画件数・観測品質・欠測理由・密度の読み方を確認できる。

## 構成

| 場所 | 内容 |
|---|---|
| `src/app/matches/` | サイドバー付きの画面枠、試合を選ぶ前の表示、試合ごとの「まとめ」「コート分析」「ショット別」「エリア別」「サーブ分析」「ポジショニング」「ポイントと映像」 |
| `src/app/(account)/` | ログインとアクセス状況（サイドバーなし） |
| `src/lib/navigation/` | サイドバーの機能と分析タブの登録、試合一覧の並び |
| `src/lib/contract/` | API契約の型 |
| `src/lib/data/` | 読み先の切り替え（サーバー専用） |
| `src/components/metrics/` | 確定・参考・範囲・出せませんの表示 |
| `src/components/court/` | コート図（メートル座標、ペアAが下・ペアBが上） |
| `src/components/app/` | 画面枠・サイドバー・閲覧確認 |
| `src/components/viz3d/`, `src/lib/viz3d/` | コート上の3D表示の部品（[README](src/components/viz3d/README.md)） |
| `src/app/dev/viz/` | 3D部品の確認ページ（デモ版のビルドだけ） |
| `src/components/shots/` | ショット別・エリア別の部品（ミス率と内訳、球速・打点高の分布、軌道とエリアのコート図、打球の一覧と判定の表示） |
| `src/components/serves/` | サーブ分析の統計カード・軌道・ポイントへのリンク |
| `src/components/positions/` | 局面切替、位置の分布、ペアと得失点ごとのエリア割合 |
| `src/components/controls/` | 選択式の切り替えなど、画面をまたぐ操作部品 |
| `src/components/{summary,points,match}/` | 各画面の部品 |
| `src/components/ui/` | shadcn/uiの生成物 |

配色はペアAが青、ペアBが橙。識別は色に加えてA/Bの文字・形でも示す。動きはOSの「視差効果を減らす」設定に従う。
