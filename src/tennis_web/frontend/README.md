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

[ローカル Web 開発用 DB](../deployment/README.md#開発用-postgresql-17) を準備し、`TENNIS_WEB_BROWSER_DATABASE_URL` にその管理用 URL、`TENNIS_WEB_BROWSER_MATCH_ID` に 試合の集計がある `match_contexts.id` を指定します。`src/tennis_web/frontend` で以下を実行します。試験用 FastAPI が同じ DB の一時 Web スキーマを使い、終了時に削除します。Google OAuth の代わりに試験用セッションを使い、申請・別プロセスの管理 CLI による承認と停止・履歴遷移・ログアウトを確認します。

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

デモ生成器はbackendの役割を代行し、指標・失点の内訳・「見えたこと」も契約の形で返す。まとめでは各指標の `value` を1つの数値として表示する。指標の行を開くと、説明と両ペアの集計に使った件数、推定の内訳、厳格な集計の範囲、算出できない理由を確認できる。選手向けの指標名・説明・理由は [statistics-ja.json](src/lib/contract/statistics-ja.json) で管理する。
コート分析では、絞り込んだ打球の `landing.practicalCall` を使って着地のイン・アウトと配球の深さを表示する。

## 画面の構成

左のサイドバーに、上から「新しい試合」、機能、試合一覧、アカウントを置き、右に選んだ試合の画面を出す。幅 1024px 未満ではサイドバーをメニューボタンで開き、中のリンクを選ぶと閉じる。URL は `/matches`（試合を選ぶ前）と `/matches/[matchId]/...` のまま。

- 新しい試合: 動画から統計を作る入力は未実装のため、押せない状態で「準備中」と示す。
- 機能: [sidebar-features.ts](src/lib/navigation/sidebar-features.ts) の `SIDEBAR_FEATURES` に、ページを実装した機能だけを登録する。対応するページのない登録は単体テストで失敗する。登録がない間は欄を表示しない。機能のページも `AppShell` の画面枠を使い、招待制のデータを表示する場合は閲覧確認（`MatchHistoryGuard` の対象パスと `next.config.ts` の `no-store`）にも加える。
- 試合一覧: 試合日（`playedOn`）の新しい順に月ごとに区切り、開いている試合を強調する。試合日のない試合は最後の「日付不明」にまとめ、取り込み時刻（`importedAt`）の新しい順、同じ時刻なら試合 ID の順に並べ、追加した日を添える。
- アカウント: 表示名とログアウト。`open-demo` ではログインなしのデモと示す。

分析タブは [analysis-tabs.ts](src/lib/navigation/analysis-tabs.ts) の `ANALYSIS_TABS` に1件登録し、`src/app/matches/[matchId]/<segment>/page.tsx` を置いて足す。単体テストが登録とページの対応を確かめる。

スマートフォンでは分析タブが折り返し、コート分析とポイント一覧の条件は「絞り込み」を押して変更する。ポイントを選んだ後は、同じ絞り込みの範囲で前後のポイントを続けて開ける。

### 統計の切り替え

試合の上部で「最善推定」と「strict」を選べます。既定は最善推定です。strict を選ぶと URL に `estimationMode=strict` が付き、同じ試合のタブ移動やポイントへのリンクにも選択が引き継がれます。別の試合を開くと既定に戻ります。最善推定がない試合では、strict を表示している理由を切り替え欄に示します。

「推定」は、[その統計に使った入力を1件以上補った印](../backend/README.md#指標の値)です。母数の判定に推定を使った場合も付きます。値が「—」の項目は、入力を補っても算出に必要な観測が足りません。「参考」は従来の参考値の表示で、strict の集計にも付きます。

詳細の「推定の根拠」で、何をどう補ったか、入力の件数、出所と元の保留理由を確認できます。複数のエリアや失点原因に共通する内訳は一度だけ表示します。記録が食い違って保留された項目は「矛盾」に分けます。規則と出所の日本語は [statistics-ja.json](src/lib/contract/statistics-ja.json) にあります。

「どうやって失点したか」の集計詳細では、勝敗または終了原因に矛盾のあるポイントを他の保留と分けます。両方に矛盾があっても、同じポイントは1回だけ数えます。

デモでは `/matches/demo-001` で切り替えを、`/matches/demo-002` で strict のみの案内を確認できます。次の画面例は、ローカルの PostgreSQL に別途作成した合成試合を招待制 API から読み込んだものです。

[最善推定のバックのミス率](docs/estimation/best-estimate.png) · [同じ試合の strict](docs/estimation/strict.png) · [strict のみの試合](docs/estimation/strict-only.png)

### サーブ分析

試合のタブとサイドバーの現在の試合から `/matches/[matchId]/serve` を開ける。サーブしたペアを選び、デュース／アドと得点／失点の4条件で比べる。カードの主表示は平均球速。詳細を開くと第1・第2の記録本数、コースと打ち方の割合、母数、参考値の区別、保留理由が見える。保存済みセルは第1・第2を合わせた指標で、レットを集計から外す。「記録されたサーブ」からその条件の全試行を、各指標の下から球速・コース・打ち方が該当する試行を開ける。どちらの一覧にも軌道を描けないサーブのポイントへのリンクがある。軌道の絞り込みには `ServeView` の第1・第2切り替えを使う。

`GET /v0/matches/{id}/serves` はページングなしで全件を返す。試合ID・世代・保存済みセルを試合詳細と照合し、行数をセルの候補数と照合する。未確定の値は対応する欠測理由を保持する。指標がない世代では未集計と示し、一部のセルが欠けた応答や世代の不一致はエラーにする。デモも同じ契約で、試合の合成打球から行と指標を生成する。

コースの割合・母数・試行一覧は実用集計のコースを使う。結果が未記録でも、採用条件を満たした推定着地はコースの母数と対応する試行一覧に入る。厳格な集計の件数と推定根拠はカードの詳細で確認できる。

軌道は4枠または重ね表示で見られ、WebGLが利用できない場合は上から見た図に切り替わる。軌道のクリックや「最初の軌道を選ぶ」ボタンでサーブを選び、`/matches/[matchId]/points?point=…` を開ける。軌道が欠測したサーブは「サーブ一覧」からもポイントを開ける。

サーブ一覧と軌道の詳細では、番号と結果を別々に扱う。番号だけが食い違う場合は「サーブ番号に矛盾」と理由を表示し、判明している結果はそのまま示す。

### ショット別・エリア別

サーブ以外の打球を、5種類（フォア・バック・フォアボレー・バックボレー・スマッシュ）と打った場所のエリア（[打点ゾーンの5区分](../../tennis_scene/analytics/README.md#stroke-and-contact-zone-analysis)）で比べる。数値は試合詳細の `shot.*` セル（`condition` は `stroke=…`・`zone=…`・`stroke=…&zone=…`）をそのまま表示し、コート図・分布の点・一覧は `GET /v0/matches/{id}/shots` の行を描く。型は [types.ts](src/lib/contract/types.ts) と `backend/openapi.json` にある。

- `shot.*` の定義が無い世代では「集計がまだ作られていません」と示す。[shot-analysis.ts](src/lib/contract/shot-analysis.ts) がページ間の世代・総数・行の契約を照合する。5つのミス率について `outcome` と `zone` が厳格な集計の根拠に、`practicalOutcome` と `practicalZone` が表示する分母・分子・推定の内訳に一致することを確かめる。
- 一覧・コート図・結果の絞り込みは `practicalOutcome` を使う。打球ごとの経路や保留理由は一覧の結果に付いたツールチップで確認できる。エリア別は `practicalZone` を使い、種類別の5区分には種類不明とセンターボレーを入れない。試合全体の判定件数は折りたたみで確認できる。
- ミス率、球速、打点高は保存済みの単一値を表示する。「集計の詳細」に母数、保留、推定の根拠、ミスの種類別内訳、10本未満の注記を置く。平均は座標を描けない打球の測定値も採用できるため、図に出せる本数と平均の採用数をそれぞれ示す。共通の軸は、両ペアの描ける測定値と保存平均を含む。
- コート図のエリア名と比較一覧はラジオグループ。Tabで入り、矢印キー・Home・Endで選択とフォーカスを移動する。帯のクリックでも選択できる。軌道は `ShotTrajectory` の連続区間ごとに描く。映像へのリンクは `/points?point=…&shot=…` で対象の打球を選ぶ。
- デモの [analytics-rules.ts](src/lib/demo/analytics-rules.ts) は同じ集計規則を実装する。[対照表](../tests/demo-analytics-rules.json) を [TypeScript テスト](tests/demo-analytics-rules.test.ts) と [Python テスト](../tests/test_demo_analytics_rules.py) で読み、厳格な判定、実用値、件数、推定の内訳を照合する。

### ポジショニング

試合タブと、サイドバーで開いている試合の「ポジショニング」から `/matches/[matchId]/positions` を開ける。サーブ打点・打球打点・ポイント終了の3局面で、各ペアの選手位置を得点と失点に分けて同じ目盛りで比べる。`PositionView` で点・密度・点と密度を切り替えられ、WebGL が使えない場合は真上から見た図を出す。図の点や「位置を選ぶ」で選択すると、対応する `/matches/[matchId]/points?point=…` を開ける。

- [位置ローダー](src/lib/data/positions.ts) は生成クライアントで `GET /v0/matches/{id}/positions` を最大500行ずつ読み、空ページを含む全ページを試合詳細の集計世代と照合する。[位置契約](src/lib/contract/position-analysis.ts) がページの範囲・件数・重複、座標系、欠測理由を確かめる。対応する集計がない試合は理由を示す。集計が古い場合や世代が食い違う場合は共通の集計更新案内を表示し、契約違反はエラーにする。デモの位置も [合成データ](src/lib/demo/positions.ts) を同じページ契約で読み込む。
- 割合はペア別の `position.zone_share`（定義版2、エリア区分 `player_position_zone.v1`）の保存値を使う。得失点ごとの3エリアを小数点なしの参考値で表示し、算出できない場合は「—」で示す。「集計の内訳」には対象枠数、エリアを判定できた枠数、理由別の保留数がある。最善推定で補ったエリアを含む割合は [集計用の枠](../backend/README.md#選手の位置) と照合する。座標が欠測でもエリアを推定できる場合がある。分布の「表示の内訳」を開くと、描画件数・観測品質・欠測理由・密度の読み方を確認できる。

### 打点の姿勢（画面は未実装）

選手×ショット種別で成功とミスのフォームを比べるためのデータ層。API の項目と定義は [backend の説明](../backend/README.md#打点の姿勢) にある。

- [姿勢ローダー](src/lib/data/shot-poses.ts) の `getShotPoseAnalysis(matchId, mode, generation)` は `GET /v0/matches/{id}/shot-poses` を500行ずつ全ページ読み、`getShotPoseDetail(...)` は1打球の骨格を読む。試合が無ければ `null`、世代の食い違いは集計更新案内（`BackendFailure("stale")`）になる。
- [姿勢契約](src/lib/contract/shot-pose.ts) は各ページの世代・件数・行の整合（値と欠測理由の排他、成功・ミス・保留の判定の形）を確かめ、`coverage` と `groups` を行から再計算して一致を求める。分位点は NumPy と同じ線形補間で、[backend が作った照合用ページ](../tests/shot-pose-parity.json) を [TypeScript テスト](tests/shot-pose.test.ts) と [Python テスト](../tests/test_shot_pose_api.py) の両方で読む。`shotPoseSequence(detail, style)` が詳細を3D表示の `PoseSequence` に変換し、骨格が無い打球は理由を返す。
- 分布（`distribution`）が `null` の組は件数と代表ショットだけを示す前提で、理由は `distributionHoldReason` にある。
- デモの [合成データ](src/lib/demo/shot-poses.ts) は同じ契約で全ショットの行と骨格を返す。値は選手・ショット種別ごとの基準にミス時のずれを加えた合成値で、骨格は打点で行の体幹・膝の値をとる説明用の動きであり、測定ではない。

## 構成

| 場所 | 内容 |
|---|---|
| `src/app/matches/` | サイドバー付きの画面枠、試合を選ぶ前の表示、試合ごとの「まとめ」「コート分析」「ショット別」「エリア別」「サーブ分析」「ポジショニング」「ポイントと映像」 |
| `src/app/(account)/` | ログインとアクセス状況（サイドバーなし） |
| `src/lib/navigation/` | サイドバーの機能と分析タブの登録、試合一覧の並び |
| `src/lib/contract/` | API契約の型 |
| `src/lib/data/` | 読み先の切り替え（サーバー専用） |
| `src/components/metrics/` | 指標の数値と集計詳細の表示 |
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
