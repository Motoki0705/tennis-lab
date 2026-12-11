# 読書ライブラリと引用探索の保存形式

読書ライブラリと引用探索が共有する外部IDと、各文書の保存仕様を示す。閲覧の入口は [研究ライブラリ](../README.md)。

## 読書ライブラリの保存形式

`knowledge/reading_library/` に論文、メモ、関係を1件1ファイルで置く。tennis-lab のタスクを持たない論文も登録できる。Git で公開されるため、メモ本文も公開を前提に書く。論文本文は一次資料URLで閲覧する。

各ファイルは YAML frontmatter を先頭に持つ通常の Markdown。ファイル名は `<id>.md`。各文書は `id`、`type`（下記）、整数の `schema_version: 1` を持つ。種類ごとの必要・任意フィールドを検査し、YAML の重複キー・alias、添付、symlink を拒否する。書き込みは [会話からの登録](../../.agents/skills/reading-library/SKILL.md#論文やメモを登録する) と [研究での採録](../../.agents/skills/knowledge-control/references/record.md#related-paper) を参照。

### 論文カード

`papers/paper-YYYY-slug.md` に `type: paper` として保存する。ID の年は1000〜9999で、slugは小文字英数字をハイフンでつなぐ。ノードと `registry/deployments.yaml` の `papers` はこのIDを参照する。

新規カードの自動 ID は `--preferred-slug` の短名、題名のコロン前の短い名前、題名から選んだ語の順で slug を決める。slug は最大30文字で、同じ年の衝突を区別する連番もこの長さに含める。ID 自体を指定する場合は `--id` を使う。

| キー | 内容 |
|---|---|
| `title` / `year` / `authors` | 題名、IDと一致する整数年、非空・重複なしの著者名の配列 |
| `source` / `external_ids` | 一次資料のHTTP(S) URL、正規化した外部IDの辞書。`doi`・`arxiv`・`openalex` のうち1つ以上は必須 |
| `author` / `summaries` | 要約と任意のMarkdown本文の書き手 `ai`、非空の要約の配列 |
| `registrations` | 1件以上の登録来歴。各行の `source` は `user_request`、`ai_registration`、`legacy_migration` または `citation_search`。探索由来の行は `search_id` と `citation_id` も持つ |
| `reading` | 1件以上の読書記録。各行は `status: unverified\|read` と `author: ai\|user` を持ち、末尾の行が現在の状態。読んだ日 `date`（`YYYY-MM-DD`）、読み方 `method`（`skim\|full`）は `read` で判明している場合に記入。経緯は `discovered_via` に記す |
| `adoptions`（任意） | タスク名から `{author, reason}` の配列への辞書。理由は非空。1本に複数タスクとタスクごとの複数の採録理由を持てる。各タスクはタスク登録簿に存在すること |

登録時に書誌情報を補完する。arXiv ID とその DOI は arXiv の書誌、DOI は Crossref、OpenAlex ID は OpenAlex、一般の論文URLではページの `citation_*` から識別子を取り出し、同じ識別子の書誌提供元で資料種別を確認する。Crossref に未登録の DOI と、章として登録された会議論文の判別には OpenAlex を使う。資料が論文であることと書誌を確認済みなら、CLIに明示して登録できる。arXivで参照する版を固定するには、版付きの一次資料URLを使う。

同一の外部IDで再登録すると既存カードに来歴・要約・採録理由を追記し、既存カードのIDと一次資料URLを保つ。識別子付きの一次資料URLと、arXiv が発行する DOI 内の arXiv ID もカードの照合に使う。一次資料URLと保存済みURL別名のどちらからも再登録できる。外部ID・URLの重複や矛盾を検査する。

### メモ

`notes/note-<32桁の小文字16進数>.md` に `type: note` として保存する。Markdown本文、`recorded_at`（秒までのUTC文字列。例 `'2026-12-12T09:00:00Z'`）、参照する1件以上の論文IDの一覧 `papers`、`author: user\|ai` と真偽値 `edited_by_ai` を持つ。ユーザーのメモはAIが整え、`author: user` と `edited_by_ai: true` を記す。AIが書いたメモは `author: ai` と `edited_by_ai: false` を記す。

### 関係

`relations/relation-<32桁の小文字16進数>.md` に `type: relation` として保存する。`from` と `to` はそれぞれ `{type, id}`。`from` は `paper`・`note` のどちらか。`to` には `paper`・`note` に加え、リポジトリ相対の既存パス `code`、既存のknowledgeノードID `node`、正の整数を持つ `issue`・`pr` を指定できる。種類は小文字snake_caseの `kind`、書き手は `author: user\|ai`、根拠は非空の `evidence` に記す。`status` は `confirmed` または `proposed`。段階1の登録CLIは `confirmed` を書く。

## 引用探索文書の仕様

`citation_map/papers/<id>.md` と `citation_map/searches/<id>.md` にYAML frontmatter付きMarkdownを置く。各ディレクトリは通常の `.md` 文書だけを許可し、PDFやsymlinkは拒否する。frontmatterの未知のキー、YAML重複キー・aliasも拒否する。本文は任意の補足で、機械処理はfrontmatterのみを読む。
探索CLI用の型・parse/serialize・入出力・検証APIは `kg_citations.py`、外部IDの共通処理は `kg_identifiers.py`（いずれもknowledge-controlの `scripts/`）。Web UIは同じfrontmatterを読む。

### 入力値の境界条件

`created_at` は文字列で、`YYYY-MM-DDTHH:MM[:SS[.小数秒]]` に `Z`・`±HH:MM`・`±HHMM` のいずれかを付ける。
例えば `'2026-11-14T22:00:00+09:00'` と `'2026-11-14T22:00:00+0900'` はともに受理する。
年は0001〜9999、日付は実在する暦日、時は00〜23、分・秒は00〜59、offsetの時は00〜23・分は00〜59とする。小数秒は秒の後の1〜6桁に限る。
timezoneなし、空白による日付/時刻の区切り、基本形式・週日付、offsetの秒、うるう秒、範囲外の値は拒否する。入力文字列は補正・切り詰め・UTC変換せず保持する。

論文カードと引用論文の `source`、および `url` 外部IDは、入力そのものが `http://` または `https://` から始まる絶対URLとする（schemeの大文字も可）。
hostはASCIIのDNS名（各labelは英数字で始まり終わる1〜63文字、中間は英数字・ハイフン、全体253文字以内、末尾のdotは可）、標準の10進4区切りIPv4、またはbracket付きIPv6を使う。IDNはpunycode表記にする。
portを付ける場合は1〜5桁の10進数、0〜65535。credentials、空白・制御文字・BOM、backslash、空host、空port、不正なIP/DNS表記を拒否する。数値・16進数で終わるhostを省略形IPv4へ補正しない。
path/query/fragmentはUnicodeやURLエンコードも保持する。`source` は大文字小文字や明示portを含め入力をそのまま保持し、URL parserによる欠けたslashの補完などはしない。`https:example.org/paper` は拒否する。

公開カードの一次資料URLとURL別名には、クエリやフラグメントを含まない公開用リンクを使う。OpenReview の `/forum?id=…` と `/pdf?id=…` は、論文を指定する `id` だけを許可する。

受理/拒否と外部IDの入力正規化の共有例は [citation-boundaries.json](../../tests/fixtures/knowledge/citation-boundaries.json)。PythonとTypeScriptのunit testはこの1ファイルを読み、同じ期待値を照合する。

### 外部ID・同一視・結合

`external_ids` は次のnamespaceから文字列への辞書。未知のnamespaceは拒否する。登録時に正規化し、保存済みの非正規形は検証エラーにする。
prefix・URL内の固定部分の大文字小文字はASCIIで照合し、Unicodeの類似文字を同一視しない。

| namespace | 正規形と入力の扱い |
|---|---|
| `doi` | `10.<4〜9桁>/<suffix>` を小文字化。`doi:` / `https://doi.org/` / `https://dx.doi.org/` を除去しURLエンコードを復号 |
| `arxiv` | `YYMM.NNNN[N]` または旧 `archive/NNNNNNN`。`arXiv:` / abs・pdf URL / `.pdf` / `vN` を除き小文字化。版は `source` に残す |
| `openalex` | `W<数字>`。OpenAlex URL・大文字小文字の差を正規化 |
| `url` | 一次資料URLの別名。上のURL条件を検証し、scheme/hostを小文字化、fragmentを除去、空pathを `/` にし空queryの `?` を省く。path/query・明示portは保持。HTTPとHTTPSを推測で同一視しない |

同じnamespace/valueを1つでも共有する文献を同一視の候補にする。候補が1件でも、両側にある全namespaceの正規化した値を照合し、1つでも異なれば結合・別名の集約をエラーにする。例えばarXivが一致してもDOIが異なる場合は拒否し、誤ったIDを明示的に訂正してから再検証する。片側にしかないnamespaceは矛盾とせず、別名として追加できる。この規則は論文カードと探索の結合と、探索文書どうしの同一視に共通で、役割や題名で矛盾を推測修正しない。

複数IDは1文献の別名としてまとめ、別名を追加しても既存の `identity_key` / 文書IDを変えない。新規の `identity_key` は `doi` → `arxiv` → `openalex` → `url` の優先順で `namespace:value` を選び、文書IDは `cite-` + そのUTF-8文字列のSHA-256先頭16桁とする。外部IDは最低1つ必要。別名追加が既存の複数文書を結ぶ場合は暗黙に片方を選ばずエラーとする。1文書に別名を集約し、引用・探索の参照をそのIDへ置換してから再検証する。題名の類似や発表年だけで同一視しない。

論文カードと探索文書の結合は `external_ids` の共通要素から導出する。arXiv 発行 DOI は結合時に対応する arXiv ID として扱い、探索の保存値と文書IDを保持する。両方の領域で外部IDの重複や矛盾を検査する。カードの引用探索由来の登録来歴と採録理由には、採録した時点の発見経路を記録する。

### 論文文書 (`type: citation_paper`, `schema_version: 1`)

| キー | 内容 |
|---|---|
| `id` / `identity_key` | 上記の不変ID / 外部ID集合に含まれる同一視キー |
| `title` / `year` / `authors` | 題名 / 年（不明はnull） / 著者配列（不明は空配列）。titleは必須 |
| `external_ids` / `source` | 外部ID辞書 / 一次資料HTTP(S) URL |
| `summary` | `available` では非空の研究要約。未読・取得失敗では空文字列を許可し、内容を捏造しない |
| `text_status` | `available`（取得済み） / `failed`（本文取得失敗） / `not_requested`（未展開の参照先） |
| `text_reason` | 取得状態の補足。`failed` のとき非空必須。他は空文字列も可 |
| `references` | 下記の参考文献行の配列。取得失敗・未読では空配列 |

参考文献は本文内の言及回数ではなく参考文献表の1行ごとに記録する。

| 行のキー | 内容 |
|---|---|
| `ref_id` / `citation` | 引用元内で一意な `ref-<数字>` / 原文の書誌表記（非空） |
| `target_id` | 同定済み文献の文書ID、未同定はnull。引用先の正規書誌・外部IDはこの文書から結合して得る。行に複写しない |
| `identification_status` | `resolved`（同定済み） / `unresolved`（候補を網羅して照会したが一意に同定できない） / `pending`（照会未完了） / `unverified`（候補の網羅性・同定の一意性を未確認）。resolvedだけtarget_idを持つ |
| `roles` | 下記の役割の配列。重複不可、複数可 |
| `decision_status` | `classified` / `unclassifiable`（役割判定不能） / `pending`（未判定） |
| `reason` / `evidence` | 判断理由（常に非空） / 根拠位置の文字列配列（節・表・ページ・本文引用等）。`classified` は1役割以上・1根拠以上必須。他の状態はrolesを空にする |
| `lookup`（省略可） | 原文から抽出した照合用の `title`（不明は空文字列）、`year`（不明はnull）、`authors` / `links`（不明は空配列）。linksはHTTP(S) URLのみ。参照先の正規書誌ではなく、照会再開に使う入力 |

未同定でも引用文脈から役割を判定できるため、同定状態と判定状態は独立させる。同じtargetへの複数行は許可するが、集計では引用元・引用先・役割を一組として数える。
レート制限・5xx・通信失敗は `unresolved` にしない。成功済みの読解・役割・根拠を保存し、失敗行と未照会行を `identification_status: pending` のまま探索を中断する。再実行は本文を読み直さず、保存済みの `lookup` または原文の書誌表記で照会を再開する。旧文書の一時失敗を未同定として確定した理由は検証エラーにし、CLIが照会待ちへ移して修復する。
検索の後続ページ・件数の整合を確認できない結果と、旧先頭ページだけの確定結果は `unverified` とする。候補不足を「一致なし」と確定せず、理由を残して探索を中断し、次回に再照会する。旧結果を戻す場合も引用原文・役割・根拠は保持し、旧target_idは理由の来歴に残す。

| rolesの列挙値 | 親 #2011 の5分類 |
|---|---|
| `foundation` | 基盤アーキテクチャ・モデル |
| `component` | 個別技術・構成要素 |
| `comparison` | 比較対象 |
| `related` | 直接関連する研究・機能 |
| `benchmark` | ベンチマーク・データセット |

### 探索文書 (`type: citation_search`, `schema_version: 1`)

| キー | 内容 |
|---|---|
| `id` | `search-<小文字英数字のkebab slug>`。実行ごとに一意。呼出側が時刻や実行名を含めて割り当てる |
| `created_at` | [入力値の境界条件](#入力値の境界条件)に従うtimezone付きISO 8601日時の文字列 |
| `root_id` | 起点論文の文書ID。入力URL/IDは起点文書のsource/external_idsから解決 |
| `roles` / `max_depth` | 展開に使う役割（非空、複数可、重複不可） / 0以上の整数。起点は深さ0 |
| `generations` | `depth`、`paper_ids`（到達した文献ID）、`expanded_ids`（その世代で本文取得失敗を確定、または読解・同定を完了したID）の辞書配列 |
| `issues` | `paper_id` と `ref_id`（文献全体の問題はnull）からなる問題箇所への参照配列 |
| `status` / `stop_reason` | 省略時は `complete` / 空文字列。`interrupted` は中断した実行で、非空の停止理由を必須とする。`complete` の停止理由は空文字列のみ |

世代は0から連続し、指定役割の `classified` かつ `resolved` な辺だけをたどる。既出文献は再度世代へ入れないが、論文文書の全ての辺は残す。各 `paper_ids` は重複不可。最大深さでは `expanded_ids: []`、それより浅い全到達文献は取得を試み、`not_requested` のままにしない。次世代の集合は前世代のexpanded_idsから得られる未出の引用先と一致させる。文献が尽きた時点で止め、空世代は作らない。最大深さを超える世代・参照切れ・不足/余分な展開はエラー。

中断した探索だけは、最後の世代の `expanded_ids` が `paper_ids` の部分集合でよく、未記録の次世代を許可する。それ以前の世代、選択役割による到達集合、参照先、issuesの規則は完了探索と同じ。中断理由は本文取得状態と分ける。例えばagyの失敗は `stop_reason: agy:cli_error` とし、その論文を取得失敗や読解成功へ書き換えない。再開時は同じ起点・役割・深さ・search IDを照合し、保存済みの読解結果から世代を組み直す。
同定に `pending` / `unverified` が残る論文は、本文が `available` でもexpanded_idsに入れず、後続世代へ進まない。共有する論文文書の修復で起点が未完了に戻る場合も、影響する全探索を中断状態に組み直す。論文文書の読解済みという事実は保持する。

`issues` はexpanded_ids内の `failed` 文献と、`unresolved` または `unclassifiable` / `pending` な行を漏れなく指す。状態・理由・根拠は論文文書から求め、探索側へ複写しない。これにより探索ごとの取得失敗・未同定・判定不能を読める。未展開の末端文献は取得失敗に数えない。保存済み文献を再利用し、同じ引用元の再読・再実行で辺の数を増やさない。論文文書を訂正した場合は、影響する探索文書の世代・issuesも同じ変更で更新する。

読書ライブラリへの採録対象は起点と、その探索の各 `expanded_ids` が記録した **全ての `resolved` 引用先**。指定役割・判定状態・`generations.paper_ids` への収録は採録の条件にしない。比較探索でも、基盤として表示された未展開の引用先を人間が採録できる。発見経路には、探索内で展開した全ての引用元についてref_id・役割・判定状態・判断理由・根拠を記入する。判定不能や根拠の空欄もその状態を明示する。未展開論文のcached参考文献にしかない引用先や、探索範囲外の文献は拒否する。

固定例は `tests/fixtures/knowledge/citation_map/`。A→B→D（比較）、A→C（基盤）、B/C→Dの合流、A→Bの比較・基盤兼用、本文取得失敗E、未同定行と役割判定不能行、読解済みで同定待ちのPを含む。テスト用の架空文献で、本番の読書ライブラリや探索一覧には入れない。

探索の入口・再開・実行条件は [knowledge-controlの手順](../../.agents/skills/knowledge-control/references/record.md#citation-exploration) を参照する。
