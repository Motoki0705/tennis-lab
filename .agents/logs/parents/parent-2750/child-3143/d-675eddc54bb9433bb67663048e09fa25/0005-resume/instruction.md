PR #3189 の正式レビュー（round 1、run `parent-2750-1da2526534f84af3821f3609cf23196a`）でmajorが5件出ました。親は5件すべてを採用します。同じbranch・worktreeで修正してください。

## 指摘と修正の要件

### 1. robots.txtの拡張行によって取得禁止が許可に変わる

`User-agent: CorpusCollector` → `Content-Signal: search=yes` → `User-agent: OtherBot` → `Disallow: [local path]` の順だと、Protego 0.7.0は拡張行でグループを分け、`CorpusCollector/1.0` に `[local path]` を許可する。RFC 9309 §2.2.4 では拡張レコードがグループ解釈を変えてはいけない。

- RFC 9309どおりにグループを解釈する（Protegoに渡す前に拡張行を除くか、自前の解釈で照合する）。Protegoと自前の解釈が食い違う場合は、許可せず判定不能として本文を取得しない。
- 既存のrobots拒否テストにこの配置を加え、本文GETが発生せず、拒否理由が台帳に残ることを確認する。

### 2. Crawl-delayとRetry-Afterの指定より早く再取得できる

同じグループに `Crawl-delay: 30`・`Request-rate: 1/60` の後で各1秒の指定があると、Protegoは後の値だけを返す。また10桁以上の `Retry-After`（例 `0000000090`）を数値として扱わず、90秒を60秒に短縮する。

- 競合する待機指定は最も厳しい値を採るか、判定不能として保留する（どちらにしたかをDESIGN.mdに書く）。正しく読める待機指定は短縮しない。
- 偽時計のテストで両方の境界を検証する。

### 3. 個人利用限定の資料を除外する追加合意が設計正本にない

2026-12-02の人間判断（#3145 のコメント https://github.com/Motoki0705/tennis-lab/issues/3145#issuecomment-7328602764 、共有memory `.agents/memory/decision/web-text-training-use-policy.md`）: 利用規約が利用を個人・私的・非商用に限る資料は、手動の1件取得を含めて使わず除外する。代わりに条件を満たす代替資料を探し、見つからない知識は品質要件を緩めず「不足」として報告する。

- DESIGN.mdの source policy に、個人利用限定の規約を除外条件として加える。硬式の規則資料の未決記述を、World Tennis版ITF『Rules of Tennis』は除外・代替資料の選定は #3145 と書き換える。
- `schemas.py` の規約判定に、個人利用限定を表す結果を加え、本文リクエストの前に `excluded` になる経路にする。その経路をテストで確認する。

### 4. 同一source IDの並行収集が本文を二重取得する

`collector.py` の取得済み確認と保存の間にsource ID単位のロックがなく、2ワーカーが同時に未登録を確認すると両方がrobotsと本文を取得する。

- 同一版・同一source IDについて、台帳確認から取得結果の確定までを直列化する。
- 同期を注入した並行テストで、本文GETが1回になることを確認する。

### 5. storage tierの退避後に同じ版IDで空の台帳が再作成される

可視版が `evict` で消え非公開版が残った状態で `CorpusStore(version)` を開くと、空の台帳が作られ、既存出典を未取得として変化した原文を同じ版ID・source IDに登録できる。storage tierの `hydrate` は再作成済みの保存先を拒否する。

- 版の新規作成と既存版の再開を明示的に区別する（例: 作成と再開で別の入口・引数）。非公開版だけが残る版を開いたら、復元（hydrate）が必要と例外で止める。
- 既存のstorage tier統合テストに、非公開版だけが残る状態から開いても可視版を再作成しないケースを加える。

## 引き渡し

pre-commit、関連pytest、`uv lock --check`、共通指示の規約テストを通してpushする。修正commitの完全HEAD、各指摘への対応（変更箇所・テスト名）と結果を報告し、PR CI完了前に `state: "done"` を返す。
