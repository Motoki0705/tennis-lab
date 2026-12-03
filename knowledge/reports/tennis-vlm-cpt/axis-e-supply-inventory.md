# 方針内のテニス本文の供給量（軸 E）

2026-12-02 JSTに、固定済みの収集版を再計数し、公開APIで論文の候補件数と少数の本文長を測った。英語の硬式論文には増量を試す候補がある。日本語ソフトは既存の指導資料・公式解説6群、13,321本文tokenを確認できた。これは出典から切り出した章節の長さで、審査後のtrain量や規則版の充足は別に確認する。 [#3145の収集判定](../../nodes/event_vlm/000002-run-i3145-tennis-domain-corpus-collection.md) · [権利方針](../../../src/tasks/event_vlm/domain_corpus/DESIGN.md#source-policy)

## 棚卸し

件数は、既存版では独立原資料群、Europe PMCでは検索結果内の固有PMCID、教材の目次では章数。本文の単位は特殊tokenなしのQwen3.5-4B。新しい本文はPMC OAI-PMHの14件だけ。既存版と新しい候補には同じ論文が含まれ得るため、量は足し合わせず、収集工程で原典・DOIを照合する。

| 資料種別・経路 | 競技・言語 | 候補母集団／本文を測った件数 | 実測token | 候補枠の本文token推定 | 利用条件・経路の判定 |
| --- | --- | ---: | ---: | ---: | --- |
| Europe PMC CC BY、PMC OAI-PMH | 硬式候補・英語 | 262／10 | 59,831 | 約157万、概算95%区間113万〜201万 | メタデータとJATSのCC BYを照合。機械取得を指定されたAPIで許可。関連性・独立性を後述のとおり要選別。 |
| 同上 | 硬式候補・日本語 | 0／0 | — | — | この検索枠で0。国内機関リポジトリでは下記の2件を確認済み。 |
| 同上 | ソフト候補・英語 | 8／4 | 12,374 | 約2.47万、概算95%区間0.66万〜4.29万 | 同じ取得条件。訂正記事、他競技との混在、トレーニング研究も含む。 |
| 同上 | ソフト候補・日本語 | 0／0 | — | — | 日英表記の検索で0。国内の日本語文献全体の件数は未確認。 |
| Wikipediaの公開記事とAction API | 硬式・ソフト、日英 | 既知の起点4記事、API総数未確認／0 | — | — | CC BY-SA 4.0。両言語でrobots HTTP 200だがユーザーエージェント行を解釈できず保留。次の収集子Issueでは #3143 の取得器で公式ダンプ（dumps.wikimedia.org、CC BY-SA）の経路を判定し、日英の関連記事の量を測る。記事のクロールとAction APIは対象外。公式ダンプは今回未取得・未計数。 [Wikimedia公式ダンプ](https://dumps.wikimedia.org/) |
| 団体・協会の公式解説、`expanded-3145-v2` | ソフト・日本語 | 既存3群／3 | 4,152 | 4,152（既存選定章節） | JSTA等。公開経路・robots・利用条件を審査済み。30条の4に基づく非公開内部学習。規則版未確定を含む。 |
| 同上 | 硬式・日本語／英語 | 既存2／1群、全3群 | 690／1,097 | 1,787（既存選定章節） | 同じ方針。日本語の地域解説と英語のTennis Canada入門等。協会の解説範囲と規則の適用範囲を照合する。 |
| 大会の公式資料、同版 | 硬式・英語 | 既存1群／1 | 1,124 | 1,124（既存選定章節） | LSUの学内大会資料。30条の4の同じ条件。大会限定。 |
| 公開指導教材、同版 | ソフト・日本語 | 既存3群／3 | 9,169 | 9,169（既存選定章節） | JSTAと栃木県連の公開資料。30条の4の同じ条件。図・OCR・利き手の条件は照合対象。 |
| 同上 | 硬式・日本語 | 既存1群／1 | 255 | 255（既存選定章節） | 公開入門教材、30条の4の同じ条件。 |
| UGA PEDB公開教材 | 硬式・英語 | 1冊・目次10章／規則章0 | — | — | 教材の自著テキストはCC BY 4.0。一部の素材は別条件。#3143の取得器でrobots HTTP 403のため保留。 |
| 掲載論文・国内機関リポジトリ、既存選定版 | 硬式・日本語 | 既存2群／2 | 5,509 | 5,509（既存選定章節） | 岡山大学・東海大学の公開本文。30条の4の同じ条件。日本語本文と英語抄録の結論不一致に注意。 |
| 掲載論文、既存選定版 | 硬式／ソフト・英語 | 既存11／2群、全13群 | 41,318／8,503 | 49,821（既存選定章節） | 個々の本文の明示許諾。新しいPMC候補との重複を照合する。 |
| NDL OpenSearch 雑誌記事索引 | ソフト・日本語題名 | メタデータ件数未確認／0 | — | — | 書誌メタデータはCC BY。要求するAPIパスのrobotsに取得禁止があり中断。書誌と本文の許諾は別。 |

Wikipediaの利用条件・入口、論文のAPI、UGAの目次、NDLの提供条件は発行者の案内を確認した。ITFのWorld Tennis版は除外記録を適用し、ISTFの直接取得とJ-STAGEの本文は既存版で除外／保留。既存版が採用した本文でも、版の分からないJSTA解説や大会限定のLSUから一般規則を確定することは保留。 [Wikimedia利用条件 §7](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content) · [Wikimedia User-Agent方針](https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy) · [Europe PMC REST](https://dev.europepmc.org/RestfulWebService) · [PMC公式取得経路](https://pmc.ncbi.nlm.nih.gov/tools/developers/) · [UGA教材の目次と許諾](https://open.online.uga.edu/tennis/) · [NDLの提供条件](https://ndlsearch.ndl.go.jp/help/api/provider) · [#3145の除外の判断](https://github.com/Motoki0705/tennis-lab/issues/3145#issuecomment-7328602764)

## 計数と誤差

- **検索枠。** Europe PMC REST `/search` の `hitCount` と `resultType=core` を使用した。共通条件は `OPEN_ACCESS:Y AND HAS_FT:Y AND LICENSE:"cc-by" AND (LANG:eng OR LANG:jpn)`、同義語展開なし。硬式候補はtitle/abstractのtennisと打法・サーブ・バイオメカニクス等を組み合わせ、卓球・テニス肘・テニスレッグ・ソフト明記を除いた。ソフト候補は `soft tennis`、`soft-tennis`、ソフトテニス。APIの262件と8件はすべて別PMCIDでメタデータは `cc by`、英語。0件はこの索引と検索式の観測結果。日本語ソフトの題名・版・技術資料はJSTA・県連・国内リポジトリの既存記録から追う。 [Europe PMC検索項目](https://dev.europepmc.org/doc/EBI_Europe_PMC_Web_Service_Reference.pdf#page=58) · [日本語資料の所在](axis-d-source-survey.md#ソフトテニス)
- **本文長。** 各層のPMCIDをソートし、seed 3261で非復元抽出（硬式英語10、他の層は最大4）。Europe PMC本文取得の予備試行ではタイムアウトとHTTP 500が続いた。再計測では本文の提供を明示するPMC OAI-PMH `GetRecord` を使い、JATSの識別子・言語と記事レベルのCC BYリンクを照合した。本文段落をNFC・空白正規化し、引用ブロック、図表、文献、付録、抄録と参照マーカーを除いた。段落ごとにtokenを計数。硬式英語10件は301,747文字、3,087〜10,047 token／件、ソフト英語4件は59,205文字、83〜4,241 token／件。 [Europe PMCの取得条件](https://dev.europepmc.org/Copyright) · [PMC OAI-PMH](https://pmc.ncbi.nlm.nih.gov/tools/oai/)
- **外挿。** 検索枠の本文量は `N * mean(L)`。未取得の抽出群を差し替えず、長さの推定では0を割り当てる計画。本調査のOAI-PMH標本は14件すべて計測できた。標準誤差は `N * sd(L) / sqrt(n) * sqrt(1 - n/N)`（有限母集団補正）、表はt分布による概算95%区間。硬式では約19.5万、ソフトは約5,705 tokenが標準誤差。小標本で、文書長の歪み・検索漏れ・版違い・著者の来歴・採用段階の欠落は区間に反映しない。
- **候補の意味。** 硬式の10件には、リンパ組織の形状比喩によるヒット1件、傷害疫学で打法の説明が背景に限られる1件がある。両方を0と置くと53,043標本文token、候補枠約139万token。20万train本文にはそこから約14.4%（10万なら7.2%）の保持が必要。これらは選別・重複・splitの歩留まりを実測する条件で、独立原典数や訓練に通る量の推定には追加の照合が要る。ソフトの4件は訂正文1件、睡眠と競技の試技手順を含む原著1件、混合競技／生理指標2件。本文量で適用版や希少な打法を補う根拠は得られなかった。 [硬式の検索誤検出](https://pmc.ncbi.nlm.nih.gov/articles/PMC9950540/) · [傷害疫学](https://pmc.ncbi.nlm.nih.gov/articles/PMC7433294/) · [ソフトの試技](https://pmc.ncbi.nlm.nih.gov/articles/PMC8988183/)
- **既存版。** 収集manifestと選定のSHA-256、個別のregistryとclean本文を照合して `expanded-3145-v2` の選定章節を同じtokenizerで再計数した。合計26独立原資料群・71,817 token。日本語ソフト6群の13,321 tokenは、このうち約19%。公開資料全体には外挿しない。既存M版の日本語ソフトは5,544 tokenで合成を含む。2026年の規則適用範囲と、出典の条件を保持した日英の比較資料を先に探す。 [収集の選定と版判定](../../nodes/event_vlm/000002-run-i3145-tennis-domain-corpus-collection.md) · [#3149の競技・言語別表](https://github.com/Motoki0705/tennis-lab/blob/fbbdd3af043e999acce2bcfb5cd215d654fe15a7/knowledge/nodes/event_vlm/000005-run-i3149-domain-corpus-review.md)

## 再現

[再現スクリプト](inventory_supply.py)をrepoルートから実行する。既存の収集版の可視・非公開データを復元し、`--hub-cache` にQwen3.5-4B固定revisionの `tokenizer.json` と `tokenizer_config.json` があるHub cacheを指定する。計測は `tokenizers 0.23.3`、`protego 0.7.0`、`pypdf 7.2.0`、`pyarrow 26.0.1`。固定モデルの重みは使わない。 [固定tokenizerの案内](../../../src/tasks/event_vlm/vlm_inputs/README.md#environment) · [収集版の復元](../../../src/tasks/event_vlm/domain_corpus/README.md#取得と抽出)

```bash
umask 077
mkdir -m 700 -p .private
test -e .private/.gitignore || printf '*\n' > .private/.gitignore
export PYTHONPATH=.
tl parent-local-jobs start --name dapt-supply --cpu-slots 1 --memory-mib 768 -- \
  .venv/bin/python knowledge/reports/tennis-vlm-cpt/inventory_supply.py \
  --run dapt-supply-new --hub-cache "$TENNIS_VLM_HUB_CACHE"
```

新しいrun名で取得から再実行する。API件数と標本は検索実行日で変わる。HTMLは#3143の `Collector.collect`、JSON/XML APIも同じCollectorの通信・robotsパーサ・ホスト単位ロック・転送停止を使う。非公開のrun配下に取得判定、取得日時、robots状態、標本の識別子、本文、ハッシュを保存する。本文の条件未確認やrobots拒否・不明の応答は計数に使わない。Gitに置くのは集計・手順・出典の参照のみ。 [#3143の取得仕様](../../../src/tasks/event_vlm/domain_corpus/README.md#取得と抽出)

取得済みの版を同じ環境で再計数するときは `--replay` を付ける。`--replay` は元のAPI応答をハッシュ照合して読み、ネットワークを使わず別の集計JSONを作る。今回の `i3261-pmc-oai` は終了値0、97.751秒。最終スクリプトで段落の二重計数を除き有限母集団補正を適用した再計数のJSON SHA-256は `772baa5e27f96ec3805ce1b444b2bb8cf7ebbe7669784bed36a12a12a06a502f`。0件の検索枠、取得経路の保留、推定値を分けて追跡できる。
