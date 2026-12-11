## 親からの補足

- 使える部品（main にマージ済み）:
  - 保存形式: `knowledge/reading_library/{papers,notes,relations}[local path]`（#4382）。Web UI は #4382 で新形式のカードを読むようになっている（Papers タブ）。
  - 検索: `.agents/skills/knowledge-control/scripts/kg_search_reading.py` と仕様 `knowledge/docs/reading-search.md`、固定の質問セット `tests/fixtures/knowledge/reading-search-queries.json`（#4385）。#4385 の PR は、Next.js の Node.js サーバーから同じ CLI を `execFile` で呼べることを確認している。Web UI はローカルで `npm run dev` / `npm start` して使う（Vercel で配信しているのは別のアプリ）。CLI が使えないとき（.venv が無いなど）は、検索欄でエラーとして表示し、別の検索方式へ黙って切り替えない。
- 実データは約120本のカードで、ほとんどが読書状態「未確認」、メモと関係はまだ無い。メモ・関係・書き手の区別の表示は、e2e 用の固定例（`.citation-e2e/` のような専用 knowledge root）で確認する。
- 書き手は3種類を見分けられるようにする: ユーザー（`author: user`, `edited_by_ai: false`）、AI が整えたユーザーのメモ（`author: user`, `edited_by_ai: true`）、AI の記述（`author: ai`）。カードの要約は AI の記述として表示する。
- 読書状態「未確認」は既定の一覧で「読んだ」と混ざらないようにする（絞り込みで選べればよい。既定値はこの子で決めてよい）。
- スクリーンショットはPR本文に載せる（`knowledge/webui/assets/` の既存の画像の更新が必要なら更新する）。
