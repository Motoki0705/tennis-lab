# 具体指示: 開発用V6 DBと選手向けの読み取りAPI

担当Issueの本文（目的・変更内容・対象外・Acceptance checklist）が仕様の正本。ここには親の判断と前提だけを書く。

## 土台

- このworktreeは、未マージのプロトタイプPR #3564（branch `feat/3538-web-prototype`、HEAD `ce6b3510b`）の上に作っている。frontendの契約の型 `src/tennis_web/frontend/src/lib/contract/types.ts`（`tennis-web.v0`）と `src/tennis_web/README.md` はそこにある。PRのbaseは `feat/3538-web-prototype` にし、本文に「#3564 の上に積んでいる」と書く。#3564 がマージされたら、親がmainへ載せ替えを指示する。
- frontendの画面・デザインは変更しない。契約の型を実データに合わせて変える必要があれば、型と合成デモ生成器（`src/lib/demo/generate.ts`）を同じPRで合わせ、`npm run typecheck`・`npm run lint`・`npm run build:demo`（`src/tennis_web/frontend/`、`npm ci` 済みでない場合は先に実行）を通す。

## 守ること

- 研究用・他担当のPostgreSQLを変更しない。特に稼働中のコンテナ `tennis-lab-3523-pg` とその中のDBには接続しても書き込まない（読むのも参照確認に限る）。開発用DBはWeb専用の新しいコンテナ（またはCompose project）とvolumeで作る。ポートはloopbackに限定し、既存の5432と衝突させない。
- 統計の算出規則を再実装しない。値は `src/tennis_scene/analytics` の結果（`metrics generate` で保存されたsnapshot、`metrics evidence`、scoped export、ORMモデル）から写像するだけにする。必要な読み取り関数がanalytics側にない場合は、analytics側に読み取り専用の関数として追加してよい（READMEも更新）。
- 静かなフォールバックを作らない。写像できない状態・エンド未解決・欠測は、エラーか `null`＋理由として表す。
- 開発用DBの構築は `knowledge/runs/run-i3392-match-sequence-analytics/repro.sh build` と同じ入力・手順（#3527 で明示した `--sequence-rules` を含む）に従う。必要な環境変数（`DATA_ROOT`・`C16_PLAYER` など）はそのrunのREADME・`v5-pins.sh` から確認する。1分以上かかる構築・照合は `tl parent-local-jobs start` で起動し、`kind: "local"` で待機を宣言する。
- backendのPython依存（FastAPI・uvicornなど）は、既存の依存管理（`pyproject.toml`・`uv.lock`）の方針に従って追加する。共有 `.venv` の更新が必要なら、その理由と手順をPRに書く（共有venvを勝手に壊さない）。

## 写像の方針（親の判断）

- 指標の値の種類: coverageが `complete` → 確定、`partial` で区間が [0,1] より狭い／分子分母がある → 範囲または参考、`unavailable` → 算出不可（理由付き）。最終的な規則は、現在のsnapshotの実際の状態を調べて決め、規則表をbackendのREADMEに書く。現状の率は区間 [0,1] が多いことが分かっている（#3545 で改善予定）。[0,1] の区間も捏造せずそのまま範囲として返す。
- 「見えたこと」は空配列で返す。選手名・ペア名は仮の表示名で、仮であることを応答で示す。映像は `videoAvailable=false`。
- 試合のIDはURLに使える安定した文字列にする（DBの連番をそのまま公開するかは判断して理由を書く）。

## 完了の受け渡し

ローカル検証（写像の単体テスト、結合テスト、OpenAPI一致テスト、開発用DBでの全指標セル照合）とpre-commit・prepushを通し、ready PRを作って `done` を返す。報告には、開発用DBの構築ログの要点（Alembic revision、クリップ数、snapshot数、所要時間）、全指標セル照合の件数と一致数、未確認事項を含める。
