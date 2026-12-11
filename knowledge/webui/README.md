# Research Library — Web UI

タスクごとの実験・知識グラフ・関連論文・横断summaryを閲覧するNext.js / React Flow UI。
保存形式は [ノード・レジストリ・summary](../docs/format.md) と
[読書ライブラリ・引用探索](../docs/papers-and-citations.md) を参照。

![研究ライブラリの実験一覧と詳細条件](assets/library.png)

![Papersの読書日順と絞り込み](assets/papers.png)

```bash
cd knowledge/webui
npm ci
npm run dev                     # localhost:3000
npm run build && npm start      # production
```

- タスクはノードと論文の採録情報から自動発見。新しいトピックにも対応。
- 実験一覧: 実験日順、6桁連番、30件ずつのページ表示。グラフも同じ条件で絞り込む。
- 絞り込み: 基本はタスク・全文/設定検索・状態。記録者・Issue・関連論文・タグは「詳細条件」に置く。各候補の件数は、その条件自身を除くほかの条件に一致するノード数。適用中の条件は詳細を閉じても常に表示し、1件ずつ・まとめて解除できる。0件になった条件は警告し、1つ外すと見つかる条件と件数を示す。
- タグ候補: 件数順で、初期表示は上位10件（種類別ではグループごと）。名前検索と「すべて表示」で低頻度のタグも選べる。種類は `src/lib/tag-groups.ts` の対応表で分け、表にないタグは「その他」。タスク名・Issue番号のタグ（ハイフン表記のタスク名は同ファイルの `TASK_TAG_ALIASES` に明示）は、ノードのあるタスク・Issueへの切替を併記する。表記の揺れは統合せず、`tag` は完全一致。
- グラフ: 前提から後続への有向線、グループの囲み、任意の関連線、zoom/minimap。初期表示と全体表示は全ノードを収める。
- 詳細: 考察、実測metrics、config、曲線、再現bundleのパス、前提・後続・関連実験、論文参照。Escapeで閉じる。
- 実験比較: 最大4件の条件・metricsを並置しCSV出力。異なる評価条件に自動の優劣を付けない。
- Papers: 読了した論文を、最新の読書日が新しい順に表示する。日付不明は末尾に置く。「すべて / 読了 / 未確認」、採録タスク、メモの書き手で絞り込める。詳細ではメモを UTC の記録時刻順に表示し、書き手を区別する。関係から別の論文やノードを開け、コードのパスと Issue・PR を確認できる。
- Papers の検索: 内容・題名・メモなどの語句に加え、「読書日・関係で探す」で日付範囲や `code:PATH` などを指定できる。検索時は全読書状態が既定。ローカルの Node.js サーバーが同じ checkout の `.venv/bin/python` で検索 CLI を実行し、CLI の順序で表示する。実行に失敗した場合は検索欄に理由を表示する。[検索仕様](../docs/reading-search.md)
- 引用探索: Papersから保存済み探索の起点を選び、役割付きマップと役割別ランキングを閲覧。件数から引用元ごとの判断理由・根拠位置へ移り、外部IDで対応した登録済みPapersの詳細を開ける。完了/中断と停止理由、照会待ち・一意性未確認・未同定・役割判定不能・本文取得失敗を区別する。問題箇所と未完了の照会情報は役割の絞り込み中も表示し、未展開論文は集計に含めない。
  - 概観: 役割ごとの関係数（押すと絞り込み）、問題箇所の数と種別、照会未完了の論文数を地図の上に常に表示する。
  - 地図: 高さは画面高の60%（320〜600px）。拡大は「拡大表示」で全画面にし、Escで戻る。拡大中は背後のページをキーボード操作の対象から外す。起点へ・選択論文へ・全体表示・ズームの操作を持ち、描画が12ノードを超えるとミニマップ（幅700px以下は非表示）を出す。
  - 大きい探索（16論文超）: 探索で到達した論文間の関係（最大16論文）と起点の主な関係6件から始め、各論文の「+数」や引用元チップで6件ずつ追加する。選択した論文は起点からの最短経路とともに描く。表示中/全体の関係数、同定済み論文数と未同定の参考文献数、省略数を常に示し（段階的な追加で全関係に達しても全件表示中と示す）、「全N関係を地図に表示」と「関係一覧で全件を読む」（50件ずつ）で全関係へ移れる。優先順は、展開済み論文、探索で辿った役割、複数の引用元から引かれる論文、同定済みの順。
  - 問題箇所: 引用元ごと/問題種別ごとにまとめ、10件を超えると折りたたんで10件ずつ表示する。各項目から引用原文・判断理由・根拠の位置・取得失敗理由を読める。
  - 詳細: 幅1200px以上は結果の横に固定表示、それ未満と拡大表示中はドロワー（700px以下は下からのシート）。結果欄から開くと見出しへフォーカスし、Escか閉じるで、最後に開いた結果欄の要素へフォーカスと表示位置を戻す。直リンク・再読込で開いた詳細はフォーカスも位置も動かさない。
- 研究サマリー: `summary.md` を表示し、根拠ノードへ遷移。
- URLにタスク・検索・フィルタ・表示・選択ノードを保持。`/?node=<id>`、`/?paper=<id>` で直接開ける。実験の論文絞り込みは `paperFilter`、Papers の検索語は `paperQuery`、読書状態は `readingStatus`（`all` / `read` / `unverified`）を使う。
- 引用探索のURLは `citationSearch`（探索ID）・`citationRole`（役割）・`citationPaper`（論文文書ID）・`citationView`（`map` / `ranking`）。例: `/?citationSearch=search-example&citationRole=comparison`。探索やPapers登録はCLIで行い、Web UIは読み取り専用。
- モバイル対応、キーボード操作、MarkdownのHTMLサニタイズ。

`KNOWLEDGE_DIR` でknowledge rootを変更可能（既定はアプリの親）。既存の
`KNOWLEDGE_NODES_DIR` / `KNOWLEDGE_RUNS_DIR` もサブディレクトリ指定に使える。
リクエストごとに正本Markdownを読むため、編集後の再読み込みで反映される。
読み込み失敗や不正なID・連番を空のライブラリに置き換えず、エラーとして表示する。
論文本文は一次資料URLから閲覧する。
`citation_map/` が無い、または保存済み探索が0件なら「探索なし」を表示する。
不正な引用文書・参照や世代の不整合・外部IDの矛盾・読み込み失敗は、ファイル名と理由を表示する。
閲覧可否は探索ごとに決め、その探索文書、世代の `paper_ids`、展開した論文の全引用先が
不正なら、その探索をエラーにする。役割の絞り込みでエラーを隠さず、無関係な探索は
マップ・ランキング・件数を保って閲覧できる。未展開論文のcached参考文献まで依存を広げない。
外部IDが衝突する場合は、登録済みPapersを経由する別名も含め、関係する全ての文書を不正とする。
Papersへの結合は不正文書を除いて再検証する。文書IDを確定できないファイル名や
不正な保存構造、一覧取得の失敗など、影響範囲を特定できない場合は全体をエラーにする。
これはUIの閲覧方針で、文書自体の受理条件やPythonの `kg_validate` / CIによる拒否は変えない。

## 検証・コードの入口

```bash
npm run lint
npm run test
npm run build
npx playwright install chromium  # 初回のみ
npm run test:e2e                 # 専用dev serverを起動
```

e2e は実ライブラリ（3137）、引用探索の `.citation-e2e/`（3138）、読書ライブラリの `.reading-e2e/`（3139）を使う。
固定例で開発確認する場合は、対象の knowledge root を手元に作成して指定する。

```bash
npx tsx tests/citation-fixture.ts
KNOWLEDGE_DIR="$PWD/.citation-e2e" npm run dev

npx tsx tests/reading-fixture.ts
KNOWLEDGE_DIR="$PWD/.reading-e2e" npm run dev
```

![固定例の引用マップ](assets/citation-map.png)

- `src/lib/{content,nodes}.ts`: Markdown のノード・summary 読込とリンク解決。
- `src/lib/reading-library.ts` / `src/components/PaperLibrary.tsx`: 論文カード・メモ・関係の読込と閲覧。
- `src/lib/citation-documents.ts`: 引用frontmatter・文書間整合性の厳密な検証、外部IDによるPapers結合。
- `src/lib/citation-library.ts`: 文書読込、外部ID衝突の全参加文書の特定、探索ごとの依存とエラーの判定。
- `src/lib/citations.ts`: 探索範囲の引用関係と、異なる引用元数による集計。
- `src/lib/explorer.ts`: 絞り込み・条件ごとの候補件数・並び順・CSV。
- `src/lib/{tag-groups,tag-facets,filter-labels}.ts`: タグの種類対応表、タグ候補の分類・表示範囲、条件の表示名。
- `src/components/ResearchExplorer.tsx`: ライブラリの状態と各ビュー。
- `src/components/{LibraryFilters,TagPicker}.tsx`: 絞り込み・適用中の条件・タグ候補。
- `src/components/{GraphView,DetailPanel}.tsx`: グラフとノード詳細。
- `src/lib/citation-view.ts`: 地図に描く関係の選択、役割別の関係数、問題箇所のまとめ（表示だけを決め、集計は変えない）。
- `src/components/{CitationExplorer,CitationMap,CitationDetail,CitationIssues,CitationEvidence}.tsx`: 概観・引用マップ・ランキング・論文詳細・根拠と問題箇所の表示。`inertOutside.ts` は拡大した地図の背後を操作対象から外す。
- `src/app/api/curves/[id]/route.ts`: 曲線。`src/app/api/papers/search/route.ts`: 読書ライブラリ検索 CLI への接続。

共有の状態・lookup・部分展開の正常/異常ケースは `tests/fixtures/knowledge/citation-boundaries.json` にあり、PythonとTSが同じ例を読む。unitとe2eは保存済みWASBの実データも検証し、探索・外部照会は実行しない。

![WASB 深さ2・全役割の概観と探索の骨格](assets/wasb-citation-overview.png)

![WASB 比較対象・深さ2の引用マップ](assets/wasb-citation-map.png)

![WASB 比較対象のランキング](assets/wasb-citation-ranking.png)

一覧のDOMはページ単位、グラフは可視範囲だけを描画する。
サーバがMarkdownを読み、検索用本文もclientへ渡す。
ライブラリが大規模になった際は本文取得と検索をサーバ側に分離する必要がある。
検索用にindexを生成する場合は、保存済みMarkdownを正本とする。
