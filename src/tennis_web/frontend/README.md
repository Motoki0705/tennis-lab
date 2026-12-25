# Tennis Web frontend

Next.js 16（App Router・Cache Components）、TypeScript、Tailwind CSS 4、shadcn/ui、Motion、React Three Fiber（three.js）。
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
npm run test:e2e      # 1440px・390pxの画面と3Dの舞台（WebGLなしを含む）、スクリーンショット（test-results/）
```

`test:e2e` はビルド済みのサーバー（既定 3539）を起動する。ほかのチェックアウトとポートが重なるときは `PLAYWRIGHT_PORT` で変える。3DはCPUで描くため、1周に数分かかる。

ブラウザ試験の結果はローカルの `test-results/` に保存します。[実行方針](../../../tests/README.md#ci-とローカル実行)と[手動の Web workflow](../../../.github/workflows/tennis-web.yml) を参照してください。

Node.js 24、npm（`package-lock.json` をコミットしている）。

### 招待制のブラウザ検証

[ローカル Web 開発用 DB](../deployment/README.md#開発用-postgresql-17) を準備し、`TENNIS_WEB_BROWSER_DATABASE_URL` にその管理用 URL、`TENNIS_WEB_BROWSER_MATCH_ID` に 試合の集計がある `match_contexts.id` を指定します。`src/tennis_web/frontend` で以下を実行します。試験用 FastAPI が同じ DB の一時 Web スキーマを使い、終了時に削除します。Google OAuth の代わりに試験用セッションを使い、申請・別プロセスの管理 CLI による承認と停止・履歴遷移・ログアウトを確認します。

```bash
TENNIS_WEB_DATA_SOURCE=api TENNIS_WEB_AUTH_MODE=required npm run build
npm run test:e2e:auth
```

試験用サーバーの起動定義は [tests/browser-auth/app-servers.ts](tests/browser-auth/app-servers.ts) にあり、公開ホームページのリンク確認（[site](../site/README.md#アプリへのリンク) の `npm run test:e2e:app`）も同じ定義でサーバーを起動します。

実映像まで検証する場合は、試合の流れからたどれるポイントの映像を登録し、そのディレクトリを `TENNIS_WEB_BROWSER_MEDIA_ROOT` に指定します。試合の流れから開いた映像の再生と、閲覧範囲や同意に基づく拒否を確認します。停止シナリオでは Next.js が接続するローカルのTCP中継を閉じ、接続拒否時に画面の再試行で復帰すること、ログアウトとアクセス申請が済んでいないと画面に出て、復帰後にやり直せることを確認します。実映像とスクリーンショットはローカルに保管します。 [ポイント映像の配置](../deployment/README.md#ポイント映像を配置する)

## データの読み先

`TENNIS_WEB_DATA_SOURCE` と `TENNIS_WEB_AUTH_MODE` をビルド・実行時に指定する。サーバーは起動時に、未設定・不明な値・ビルド時と異なる値なら終了する。

| 値 | 読み先 |
|---|---|
| `demo` | [合成デモデータ](src/lib/demo/generate.ts)。実在の選手・試合を含まない |
| `api` | 招待制で閲覧できる試合を Next.js サーバー経由で取得。認証モードは `required` |

デモを認証なしで閲覧する場合は `TENNIS_WEB_AUTH_MODE=open-demo` を明示する。`*:demo` スクリプトはこの構成を設定する。`demo` でも `required` を指定すると、Google ログイン・アクセス申請・承認を経て合成データを表示する。認証の設定値と申請から閲覧までの操作は [デプロイメント README](../deployment/README.md#google-アカウントで申請して閲覧する) を参照する。

招待制の試合ページは `Cache-Control: no-store` を返す。履歴の戻る・進むで試合内容を先に隠し、承認とセッションを再確認する。確認に成功すれば最新の閲覧範囲でページを読み直し、拒否または確認に失敗した場合はアクセス画面へ移る。開いたままの画面には次の遷移や再取得で停止が反映される。

デモ生成器はbackendの役割を代行し、指標・失点の内訳・「見えたこと」も契約の形で返す。指標の日本語名と説明は [statistics-ja.json](src/lib/contract/statistics-ja.json) で管理する。

## 画面の構成

左のサイドバーに、上から「新しい試合」、機能、試合一覧、アカウントを置き、右に試合を選ぶ画面を出す。試合ページは3Dに場所を使うため、どの幅でもサイドバーを上のバーのメニューボタンで開く（試合を選ぶ画面は幅 1024px 未満だけ）。中のリンクを選ぶと閉じる。URL は `/matches`（試合を選ぶ前）と `/matches/[matchId]` の2つ。

- 試合を選ぶ画面: 新しい順のカードに、日付・会場・2つのペア・ゲーム数を置く（[match-cards.tsx](src/components/app/match-cards.tsx)）。背景のコートは、3Dの舞台がない画面（ログイン、見つからない試合を含む）で共通の[静止画](src/components/court/court-backdrop.tsx)。
- 新しい試合: 動画から統計を作る入力は未実装のため、押せない状態で「準備中」と示す。
- 機能: [sidebar-features.ts](src/lib/navigation/sidebar-features.ts) の `SIDEBAR_FEATURES` に、ページを実装した機能だけを登録する。対応するページのない登録は単体テストで失敗する。登録がない間は欄を表示しない。機能のページも `AppShell` の画面枠を使い、招待制のデータを表示する場合は閲覧確認（`MatchHistoryGuard` の対象パスと `next.config.ts` の `no-store`）にも加える。
- 試合一覧: 試合日（`playedOn`）の新しい順に月ごとに区切り、開いている試合を強調する。試合日のない試合は最後の「日付不明」にまとめ、取り込み時刻（`importedAt`）の新しい順、同じ時刻なら試合 ID の順に並べ、追加した日を添える。選手は登録名だけを並べ、未登録の選手は「ほか2人」と人数で示す（選手 ID は出さない）。
- アカウント: 表示名とログアウト。`open-demo` ではログインなしのデモと示す。

### 試合ページ

1つの試合を1ページで、選んだ1人の選手の数値として縦に読む。上（スマートフォン）か左（PC）に3Dの[舞台](#3dの舞台)が残り、いま読んでいる節の打球・フォーム・ポイントを映す。サーバーが試合詳細（`view=full`、最善推定）・`/shots`・`/serves`・`/positions`・`/shot-poses` を一度に読んで世代を照合し、[page-model.ts](src/lib/analysis/page-model.ts) が4人分の表示用データをまとめる。選手の切り替えはブラウザ内で済み、再読み込みもスクロール位置の移動もない。

- 選手の選択: `?player=<playerId>` に置く。URL に選手がなければ、前回選んだ登録名（このブラウザに保存）と同じ名前の選手を開く。該当がなければ「誰の振り返りをしますか？」で選んでもらい、勝手には選ばない。未登録名の選手は「ペアAの前衛」のように示し、名前を保存しない。規則は [players.ts](src/lib/analysis/players.ts)。
- 上部のバー: メニュー、試合名とスコア、4人の切り替え（ラジオグループ。矢印キー・Home・End で移動）。その下の節への移動も画面に残る。選手と開いたポイントは `history.replaceState` で URL を置き換えるため、戻るで試合ページを離れる（履歴の移動ごとに閲覧確認と再読み込みが入るため）。
- 節の並び: 今日の3つに続けて 試合の流れ → キー数値 → どう失点したか → ショットと打った場所 → フォームの比較 → 配置と打球 → 重要ポイント・ラリーの長さ → サーブ → 配球 → ポイントと映像。登録は [sections.ts](src/lib/analysis/sections.ts) の1か所で、部品は [match-analysis.tsx](src/components/analysis/match-analysis.tsx) の `SECTION_VIEWS` に置く。
- 節の中の部分: 数値・棒・表の欄・カードを押すと選ばれ、舞台がその打球だけになる。下の1行に選んだ部分の件数と「ポイントで見る」を置き、該当するポイントの一覧を開く。選んだ部分は選手を切り替えても残るが、切り替えた先の選手にない部分は選んでいないものとして扱う。節と舞台はこの判断を [section-parts.ts](src/lib/analysis/section-parts.ts) の1か所から読む。
- 今日の3つ: 強み・課題・次の練習を最大1枚ずつ、その選手の数値1つと元の節へのリンク（必要ならポイントの一覧）を添えて出す。どの規則も10本（10点）未満からは判断せず、当てはまる規則のない枠は出さない。規則と閾値の正本は [insights.ts](src/lib/analysis/insights.ts)。
- 試合の流れ: ゲームごとに1列、ポイントごとに1つの丸を置く。どのゲームか分からないポイントと、カウントが食い違うため API がゲームとして返さないポイントは、最後の「確定できない」の列に置く。デュースは通常のゲームが3-3、ファイナルゲームが6-6から（[game-score.ts](src/lib/analysis/game-score.ts)）。
- キー数値: 次の4つだけを出し、押した数値を4人で並べる。定義の正本は [key-numbers.ts](src/lib/analysis/key-numbers.ts)。

  | 表示 | 元の値 |
  |---|---|
  | 1stサーブの確率 | 選手セル `serve.first_in_rate` |
  | サーブ時の得点率 | 選手セル `serve.point_win_rate` |
  | レシーブミス率 | 選手セル `return.in_play_rate` の補数（エースを含む） |
  | 失点のうち自分のミス | ポイント一覧から数える。ペアの失点（終わり方と打った人が分かるもの）のうち、本人のネット・アウト・ダブルフォルト |

- 少ない本数: 10本（10点）未満は割合にせず「8本中3本」と書き、0本の欄は出さない（[small-sample.ts](src/lib/analysis/small-sample.ts)）。映像から推定した値（打った人など）を含む節は、節の見出しに「推定を含む」を1つだけ付ける。最善推定がない試合は、わからない値を補わずに集計していることを「データについて」に1行で示す（strict でも打った人などの推定は残るため、確かめた値だけとは書かない）。
- 打球の結果: 節・3Dの線の色・打球の説明は、どれも集計が数えた打った人・球種と実用の判定（`practicalOutcome`、着地は `practicalCall`）を読む。同じ打球が場所によって違う結果になることはない。集計も判断できなかった打球は「結果不明」。着地の判定だけがない打球は、打球の結果がアウトならアウトとする（[placement.ts](src/lib/analysis/placement.ts)）。
- ショットと打った場所: 5種類 × 打った場所の5区分のミス率。選んだ選手が1本も打っていない種類の列と場所の行は出さない（並びは固定）。保存済みの `shot.*` 選手セルの実用値を表示し、`/shots` の行と件数を照合する（[shot-grid.ts](src/lib/analysis/shot-grid.ts)）。
- フォームの比較: 球種を1つ選び、別の選手・自分の成功とミス・自分の別の1本と比べる。[フォームの比較の規則](#フォームの比較の規則)を参照。
- 配置と打球: 本人が打った瞬間（`shot_contact`）の4人の位置から、自分たちと相手の陣形（2人とも前・雁行陣・2人とも後ろ、相手が雁行陣なら前衛の左右）で打球を分け、配置ごとのミス率とコース（ストレート・センター・クロス）を出す。図は打った人のコートを手前、打った人を右側にそろえ、4人は配置ごとの中央値に置く。4人の位置がそろわない打球は数えるだけで推測しない。区分と印の規則の正本は [formation.ts](src/lib/analysis/formation.ts)。
- 重要ポイント・ラリーの長さ: どちらかがそのポイントでゲームを取れるポイント（アドバンテージを含む）とデュースを重要ポイントとし、自分のミスで終わった割合を通常と並べる。ラリーは3球まで・4〜6球・7球以上に分け、ペアの得点率と自分のミスの点数を出す。規則の正本は [pressure.ts](src/lib/analysis/pressure.ts)。
- サーブ・配球: デュース／アドごとの1stサーブと得点。軌道と着地点は舞台に出る。サイドが分からないサーブは件数だけ添え、キー数値と同じ `/serves` の行を数える。1stサーブと得点はポイントごとに1回数える。1stサーブは、サーバーがその選手の `serve.first_in_rate` に数えたサーブ（行の `practicalPopulation.firstServe`）だけを数え、`serveNumber` からは判断しない。得点のサイドはそのポイントのどれかのサーブが示すサイド（2本のサイドが食い違えば止める）。配球はサーブ以外で入った打球の深さ3区分の割合。
- ポイントの引き出し: どの節からも同じ引き出しでポイントを開き、舞台がその3Dを再生する。引き出しは舞台の下（PCは右）に重なり、打球の一覧・映像・前後のポイントを置く。`?point=…&shot=…` で特定の打球から始まる。再生中の打球は一覧でも強調される。
- 出さないもの: 推定方式の切り替え、値ごとの推定・参考の印、集計の詳細・推定の根拠・厳格な集計の範囲・保留理由・矛盾・内部コード、36指標の表。ページ末尾の「データについて」に、勝敗が分かったポイントと結果を確認できた打球の件数、3Dの人の形の出典、選んだ選手の集計から外したものの件数だけを置く。

### 3Dの舞台

[stage.tsx](src/components/stage/stage.tsx) が1つの canvas を保ち、ページから受け取った内容だけを映す。内容は3種類で、どれもページの表示用データから作る純粋なデータ（`src/lib/stage/`）。3D・2Dの代わりの図・テストが同じものを読む。

| 内容 | いつ | 映すもの |
|---|---|---|
| 打球の場面（[section-scenes.ts](src/lib/stage/section-scenes.ts)） | 数値・失点・ショット・配置・重要・サーブ・配球の節 | 節が数えた打球の軌道と、打点か着地点。床に区域ごとの数値。代表の1本の瞬間の4人。位置を測れない打球の本数は見出しの下に書く |
| ポイントの再生（[replay.ts](src/lib/stage/replay.ts)） | ポイントを開いたとき、流れ・映像の節（その選手の決定打で終わる最も長いポイント） | 4人とボールの動き、いまの1球の軌道。全体・追いかける・選手の目線・真上の視点、速さ、1球ずつの移動 |
| フォームの比較（[form-scene.ts](src/lib/stage/form-scene.ts)） | フォームの節 | 2本のスイングを、腰の位置と打つ瞬間をそろえて重ねるか並べる。選んだ項目の線と数値 |

- 動きは `/api/matches/[matchId]/points/[pointId]/motion` と `/api/matches/[matchId]/shot-motions` から、必要になったときだけ読む。形式と欠測理由は [backend の説明](../backend/README.md) にある。ページと世代が違えば `409` になり、読み込み直しを促す。
- 欠測は埋めない。体か球の値がないコマでは、その人・球を消す。軌道の途切れた区間は線でつながず、コマの間の姿勢も同じ人の続いたコマの間でだけ補う。動きのないポイントと、打点のコマに体がない打球は、そのことを書く。
- 人の形は [public/body/](public/body/) の1体で、[export_body_rig.py](scripts/export_body_rig.py) が書き出す。選手ごとに違うのは、映像から推定した背の高さ・手足の長さと動きだけ。顔の特徴は残していない。出典と変更点は同じ場所の `ATTRIBUTION.txt`。ラケットは復元していないので描かない。
- WebGL がない・止まった・3Dの部品を読み込めないときは、同じ内容を真上のコート図と線の人で描き、打球からポイントを開ける。止まった3Dと、読み込めなかった部品・動きは、舞台のボタンでやり直せる。「視差効果を減らす」設定では自動で再生せず、フォームは打点で止まる。
- カメラは、見出しと操作に隠れない範囲にコートがちょうど入る所に立つ。舞台が低いほど、後ろと横からの視点は低く構え、真上からの視点はコートを横に倒す（[camera.ts](src/lib/stage/camera.ts)）。場面に立つ1球を打った選手がコートの外へ走っていれば、その全身が入る所まで下がる。フォームでは、測る球の位置や速さの矢印も画面に入れる。
- 3Dの上の文字は重ねない。区域の名前は重なるときに数値だけにし、それでも重なる数値は上へずらす。フォームの数値は必ず出し、見出しや操作の下になるときはその外へずらす。選手の名前は、近くに空きがなければ出さない（[labels.ts](src/components/stage/labels.ts)）。低い舞台では、選んだ選手のほかは印だけにする。
- スマートフォンで舞台をたたむと、再生も新しい読み込みも止まり、開いたときに読んでいる節へ移る。「全画面で見る」は、動画しか全画面にできない iPhone の Safari では、舞台をページの上いっぱいに広げる（[use-big.ts](src/components/stage/use-big.ts)）。
- 再生の線は、どこを押してもその時刻へ移り、そのままなぞれる（[scrubber.tsx](src/components/stage/scrubber.tsx)）。
- 時刻（[clock.ts](src/lib/stage/clock.ts)）と文字の位置は毎フレーム変わるため、React の外に置く。描画は変化があるときだけ行う。
- WebGL の描画部品は `src/components/stage/three/` に閉じ、ほかから直接は読まない（最初の表示に three.js を含めないため）。
- 3Dの部品・人の形・ブラウザーの描画機能は、試合を読み込んでいる間に用意する（[prepare.ts](src/components/stage/prepare.ts)）。最初の3Dが出るまでは、同じ位置に同じ大きさのコートの[静止画](src/components/court/court-backdrop.tsx)を置く。
- シェーダーはページを止めずに用意してから映し、一度用意したものは canvas がある間は捨てない（[shaders.tsx](src/components/stage/three/shaders.tsx)）。自前のシェーダーを足すときは、同じファイルの `ownShaders` にも1つ加える。加え忘れると、それを使う節へ戻るたびに作り直しになる。

### フォームの比較の規則

規則の正本は [form.ts](src/lib/analysis/form.ts)（項目・差の基準・代表の1本）と [form-study.ts](src/lib/analysis/form-study.ts)（だれと比べるか）。

- 項目は、打点の高さ・前後・体からの遠さ、腰の速さ、体の傾き、膝の曲がり。別々のカメラの組で測っても値が合う項目だけを球種ごとに出す。根拠は [run-meiji-contact-form](../../../knowledge/runs/run-meiji-contact-form/README.md)。手の速さ、腰と肩のねじれ、手首から球までの距離はカメラによる差が大きく、出さない。
- 点は1本ずつの打球。中央値の差が球種ごとの基準（`FORM_GATES`、カメラによる差）を超え、両方に5本以上あるときだけ「打点が約0.18 m高い」のように言葉にする。「はっきりした違いはありません」と書くのは本数が足りる項目についてだけで、足りない項目には測れた本数と「違いは言えません」を添える。
- 3Dに立つ1本は、最初は全項目の中央値に最も近い実際の打球。点を押す・なぞる・矢印キーで選び直せる。平均の姿勢は作らない。
- 利き手は選手ごとに、フォア・バック・ボレーで球が体のどちら側にあったかから決める（サーブの球は頭の上なので使わない）。2人の利き手がどちらも決まり、違うときだけ左右を反転し、そのことを舞台に書く。

### データの照合

- [shot-analysis.ts](src/lib/contract/shot-analysis.ts) は `/shots` のページ間の世代・総数・行の契約を照合し、5つのミス率について `outcome`・`zone` が厳格な集計の根拠に、`practicalOutcome`・`practicalZone` が分母・分子・推定の内訳に一致することを確かめる。`shot.*` の定義がない世代では、その節で「集計がまだ作られていません」と示す。
- [serve-analysis.ts](src/lib/contract/serve-analysis.ts) は `GET /v0/matches/{id}/serves`（ページングなし）の試合ID・世代・保存済みセルを試合詳細と照合し、行数をセルの候補数と、`practicalPopulation.firstServe` の本数を各選手の保存済み `serve.first_in_rate` と照合する。
- [位置ローダー](src/lib/data/positions.ts) は `GET /v0/matches/{id}/positions` を最大500行ずつ読み、全ページを試合詳細の集計世代と照合する（[位置契約](src/lib/contract/position-analysis.ts)）。位置は配置と打球の節が使う。
- 集計が古い場合や世代が食い違う場合は共通の集計更新案内を表示し、契約違反はエラーにする。
- デモの [analytics-rules.ts](src/lib/demo/analytics-rules.ts) は同じ集計規則を実装する。[対照表](../tests/demo-analytics-rules.json) を [TypeScript テスト](tests/demo-analytics-rules.test.ts) と [Python テスト](../tests/test_demo_analytics_rules.py) で読み、厳格な判定、実用値、件数、推定の内訳を照合する。

### 打点の姿勢

フォームの比較の節が使うデータ層。API の項目と定義は [backend の説明](../backend/README.md#打点の姿勢) にある。

- [姿勢ローダー](src/lib/data/shot-poses.ts) の `getShotPoseAnalysis(matchId, mode, generation)` は `GET /v0/matches/{id}/shot-poses` を500行ずつ全ページ読む。試合が無ければ `null`、世代の食い違いは集計更新案内（`BackendFailure("stale")`）になる。
- [姿勢契約](src/lib/contract/shot-pose.ts) は各ページの世代・件数・行の整合（値と欠測理由の排他、成功・ミス・保留の判定の形）を確かめ、`coverage` と `groups` を行から再計算して一致を求める。分位点は NumPy と同じ線形補間で、[backend が作った照合用ページ](../tests/shot-pose-parity.json) を [TypeScript テスト](tests/shot-pose.test.ts) と [Python テスト](../tests/test_shot_pose_api.py) の両方で読む。打点の位置と腰の速さ（`contactForm`）は、図に描く球と腰の位置から計算し直して、値と合わないページを拒否する。
- デモの [合成データ](src/lib/demo/shot-poses.ts) は同じ契約で全ショットの行を返す。値は選手・ショット種別ごとの基準にミス時のずれを加えた合成値で、測定ではない。3Dの動きも[合成](src/lib/demo/motion.ts)で、打点で行の値をとる。成功とミスの差を見せるため、demo-003 の A2 だけフォアのラリーでミスしやすくしてある（`weakStroke`）。

## 構成

| 場所 | 内容 |
|---|---|
| `src/app/matches/` | サイドバー付きの画面枠、試合を選ぶ前の表示、試合ページ |
| `src/app/(account)/` | ログインとアクセス状況（サイドバーなし） |
| `src/lib/navigation/` | サイドバーの機能の登録、試合一覧の並び |
| `src/lib/analysis/` | 試合ページの表示用データ（選手の選択、今日の3つ、キー数値、ショットの表、フォーム、配置と打球、重要ポイント、サーブ、配球、節の登録） |
| `src/lib/contract/` | API契約の型 |
| `src/lib/data/` | 読み先の切り替え（サーバー専用） |
| `src/components/court/` | コート図（メートル座標、ペアAが下・ペアBが上） |
| `src/components/app/` | 画面枠・サイドバー・閲覧確認 |
| `src/lib/stage/` | 舞台が映す内容（打球の場面・再生・フォーム）、カメラ、時刻。純粋なデータと計算 |
| `src/lib/motion/` | 動きのデータの展開、骨格の計算、打った人を基準にした座標 |
| `src/components/stage/` | 舞台の見出し・操作・2Dの代わりの図。`three/` は WebGL の描画 |
| `public/body/` | 3Dの人の形と出典 |
| `src/components/analysis/` | 試合ページの各節、上部のバー、ポイントの引き出し |
| `src/components/controls/` | 矢印キーで選ぶラジオの動作 |
| `src/components/{points,match}/` | ポイントの映像、ペアの印・デモ表示 |
| `src/components/ui/` | shadcn/uiの生成物 |

配色はペアAが青、ペアBが橙。識別は色に加えてA/Bの文字・形でも示す。動きはOSの「視差効果を減らす」設定に従う。
