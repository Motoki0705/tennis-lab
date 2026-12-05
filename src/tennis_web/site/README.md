# Tennis Web site

プロジェクトの公開ホームページ。左に波打つ幾何的な3D（線のリボン）、右に実際のラリーの3D再構成（選手4人の点群とボールの軌道）を薄く重ね、右上のリンクから[アプリ](../frontend/README.md)へ誘導する。親Issue: #3538。

Next.js 16（App Router・静的出力）、TypeScript、Tailwind CSS 4、React Three Fiber（three.js）。秘密情報・API接続を持たず、`next build` が `out/` にHTML・JS・資産だけを書き出す。
`node_modules/next/dist/docs/` に、このバージョンのNext.jsの文書がある。

## 起動

Node.js 24、npm（`package-lock.json` をコミットしている）。

```bash
cd src/tennis_web/site
npm ci
cp .env.example .env.local   # アプリへのリンク先。既定値は持たない
npm run dev                  # http://localhost:3200
npm run lint
npm run typecheck
npm test                     # 資産の読み取り・リンク先・帰属文・シェーダーの閾値・配置の単体テスト
npm run build                # out/ に静的出力
npm run test:build           # out/ に手元のパス・サーバー設定・鍵がないこと
npm run preview              # out/ を http://127.0.0.1:3200 で配信
npx playwright install chromium
npm run test:e2e             # 1440px・390px、両シーンの動き、動きを減らす設定、WebGL無効、リンク、Credits、フレームレート、録画（test-results/）
```

`test:build` と `test:e2e` は、ビルドと同じ `NEXT_PUBLIC_TENNIS_WEB_APP_URL` を環境に置いて実行する（`.env.local` は自動では読まれない。`set -a; . ./.env.local; set +a`）。
CIは [.github/workflows/tennis-web.yml](../../../.github/workflows/tennis-web.yml) の `site` jobで同じ順に実行し、スクリーンショット・フレームレート・録画を成果物として残す。同じworkflowの `scope` jobが [tennis-web-scope.sh](../../../.github/scripts/tennis-web-scope.sh) でイベントのgit差分を見て、変更のあったアプリのjobだけを走らせる（判定の規則はスクリプトの冒頭、テストは [test_ci_scope.py](../tests/test_ci_scope.py)）。

## アプリへのリンク

| 名前 | 用途 | 段階 |
|---|---|---|
| `NEXT_PUBLIC_TENNIS_WEB_APP_URL` | 右上「アプリを開く」の行き先。`http(s)://host[:port][/path]` | ビルド時（静的HTMLにそのまま書き込む） |

形式の正本は [app-url.ts](src/lib/app-url.ts)。未設定・http(s)以外、ユーザー名やパスワード・クエリ・フラグメントを含むURL、区切りの欠けた入力（`http:/localhost:3000` など）は、補正せずに `dev`・`build` ともエラーで止まる。エラーには変数名と許容する形式だけを出し、値は出さない。当面の行き先はlocalhostのアプリ（`http://localhost:3000`）。公開アドレスが決まったら、この変数を変えてビルドし直す。

アプリは招待制で、未ログインの訪問者はリンク先からログイン画面へ進む。Googleログイン・申請まで含めてlocalhostで起動する手順は、[deployment README](../deployment/README.md#google-アカウントで申請して閲覧する)（開発用DB・API・frontendの `.env.local`）に従う。frontendの `npm run dev:demo` は認証を省く `open-demo` 構成で、リンク先で試合一覧に直接進む。ログインなしで見た目だけを確かめる用途に限る。

右上のリンクから未ログインでログイン画面に着くことは、`npm run test:e2e:app` で確かめる。アプリの[招待制のブラウザ検証](../frontend/README.md#招待制のブラウザ検証)と同じ前提（`TENNIS_WEB_BROWSER_DATABASE_URL`・`TENNIS_WEB_BROWSER_MATCH_ID`、`api`・`required` でビルドしたアプリ）で、同じ試験用サーバー（使い捨てWebスキーマのAPIと `npm run start`、`http://127.0.0.1:3540`）を起動する。サイトはそのアドレスでビルドしてから実行する。

```bash
export NEXT_PUBLIC_TENNIS_WEB_APP_URL=http://127.0.0.1:3540
npm run build
npm run test:e2e:app   # 1440px・390px、スクリーンショットは test-results/app/
```

## 3D資産

`public/scene/rally.json`（配置と入力の記録）と `public/scene/rally.bin`（int16ミリメートルの座標）は、固定したV6リリースの1クリップから [scripts/export_scene_asset.py](scripts/export_scene_asset.py) で書き出す。

```bash
# リポジトリルートで。パスは絶対パスで渡す
.venv/bin/python -m src.tennis_web.site.scripts.export_scene_asset \
  --v6-root "$PWD/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6" \
  --joint-regressor "$PWD/ckpt/body_models/gvhmr/smpl_neutral_J_regressor.pt" \
  --body-model "$PWD/ckpt/body_models/smplh/neutral/model.npz" \
  --out-dir "$PWD/src/tennis_web/site/public/scene"
```

| 入力 | SHA-256 |
|---|---|
| V6 `manifest.json` | `24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955` |
| `video_000/clip_002` の `scene.npz` | `087fab056d34283bb1abe684ea0056b099fb17523257bf44714badfebc807a78` |
| 同 `scene.metadata.json` | `bc174c80c8ad2d12f279ccb21e98c892541f7eba791e6c1721b1cb476d24628d` |
| SMPL関節回帰行列（ルート関節と頭の関節の位置だけに使う） | `70e3213bd30fe8d8ce37b54675282745e406f915a51511a003aeff99b6da04cf` |
| SMPL+H neutral `model.npz`（顔の頂点を決める静止姿勢と skinning weights だけに使う） | `a60a7e29d33f09ef1a6352907e2f485e161f471330ca40592764374063e751df` |

スクリプトはmanifestのSHA-256を固定値と、`scene.npz` とsidecarをmanifestの記録と照合してから読む。区間は source frame 855〜1274（約7秒、7打・3バウンド）を2フレームおきに使い、29.97fpsの210フレームにする。4人の体と、ボールの3D位置がこの区間で全フレーム有効であることを要求し、欠けていれば止まる。
体の配置は [smpl_court.py](../../tennis_scene/visualization/rendering/smpl_court.py) の `smpl_vertices_to_court` を使う。出力は `rally.bin` 2,581,740 bytes（SHA-256 `708653a4…`、`rally.json` に全桁）で、同じ入力からバイト単位で再現する。

体はモデルの面（faces）・パラメータ・ファイルを含めず、配置済みSMPL頂点のうち最遠点サンプリングで選んだ512点の位置だけを書き出す。
ホームページは誰でも見られるので、顔の頂点はサンプリングの前に除く（親 #3538 の合意: 体表の点とボール軌道は公開し、顔・映像は含めない）。顔の定義と頂点数は `face_vertex_ids` のdocstringが正本で、SMPLの頭部（skinning weightが最大の関節が頭）のうち静止姿勢で頭の関節より前にある頂点（目・鼻・口・頬・顎・額）を除き、耳・後頭部・頭頂は残す。除いた頂点と残した512点の番号は `rally.json` の `body_vertices` に記録する。
この点群はSMPL-X Body・SMPL Bodyの頂点の一部として、CC BY 4.0で配布する（根拠は [LICENSES.md](../../../LICENSES.md#pipeline-outputs) のPipeline outputs）。スクリプトは帰属・ライセンスへのリンク・変更点を `public/scene/ATTRIBUTION.txt` に同時に書き出し、`rally.json` の `license` から参照する。`/credits` はビルド時にこのファイルを読んで表示し、ホーム右下の「Credits」からリンクする。
体の生成に使ったモデル自体の条件（商用目的の出力生成の制限）は残るので、研究プロジェクトの紹介として非商用で公開する。

## 構成

| 場所 | 内容 |
|---|---|
| `src/app/page.tsx` | 見出し・右上のリンク・3Dの舞台。静的HTMLとして出力する |
| `src/app/credits/page.tsx` | 体の点群の帰属表示（`ATTRIBUTION.txt` をビルド時に表示） |
| `src/components/hero/hero-stage.tsx` | 3Dの舞台を遅延読み込みし、エラー境界で隔離する |
| `src/components/hero/stage.tsx` | Canvas、資産の読み込み、画面外での停止、画素比の調整 |
| `src/components/hero/stage-view.ts` | 1つのCanvasに2つのシーンをそれぞれのカメラで描く。カメラの光軸を左右（スマートフォンでは上下）にずらす |
| `src/components/hero/ribbon.ts` | 左の線のリボン。形はGPUで時刻から計算する |
| `src/components/hero/rally.ts` | 右の再構成。コート線、体の点群、ボールと残像、全軌道、バウンドの波紋 |
| `src/lib/scene-asset.ts` | `rally.json` / `rally.bin` の読み取りと検査 |
| `src/lib/attribution.ts` | `ATTRIBUTION.txt` の読み取り。CC BY 4.0へのリンクがなければビルドを止める |
| `src/lib/stage-layout.ts` | 画面幅ごとの配置とカメラ距離 |
| `scripts/serve-static.mjs` | `out/` をローカルで配信する（プレビューとブラウザテスト用） |

動きの速さは1つの時計で決める。リボンは実時間の0.55倍、ラリーは0.5倍で再生し、ループの継ぎ目では体とボールをフェードさせる。
OSの「視差効果を減らす」設定では、1枚の静止した構図だけを描いて止まる（CSSの登場アニメーションも止める）。
390pxなどの縦長の画面では、ラリーを上、リボンを下に置く。シェーダーの `smoothstep` は閾値を昇順で渡し、減衰は `1.0 - smoothstep(...)` で書く（GLSL ESでは降順の結果が未定義）。画素比は1.75を上限にし、45fpsを保てない端末では下げる。舞台が画面外に出たら描画を止める。
3D資産を読み込む前もHTMLの見出しとリンクは表示され、背景はCSSのグラデーションで崩れない。資産の読み込みに失敗した場合はコンソールにエラーを出し、リボンだけを描く。
WebGLを使えない端末では、3Dの舞台の失敗をエラー境界で受け止めてコンソールに出し、同じ光の静止した背景（CSS）に置き換える。見出しとリンクはそのまま使える。
