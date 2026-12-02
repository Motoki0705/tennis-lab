---
id: run-i3149-domain-corpus-review
type: run
task: event_vlm
sequence: 4
recorded_at: '2026-12-02'
title: テニス知識コーパスの独立レビュー round 1
issue: 3149
provider: codex
date: '2026-12-02'
status: running
summary_impact: none
config:
  release: curated-3146-v2-r1
  collection: expanded-3145-v2
  selection_sha256: 40126d482f3137d4096cc344f8f91a07adcec2224e175cbd583a93ecb681defe
  seed: 314901
  sample_sha256: b1f9f1db332cc4d517459324224fe6ab0118fc2f5abf21e47336711c69b8ee81
  fixed_anchors_sha256: cfd49b70a578360041d6cfaaf6d10a81cd43e98d8a6fdb7b4d52c6b6c9020da1
  tokenizer_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  tokenizers_version: '0.23.1'
metrics:
  n_qwen_body_tokens: 19536
  n_knowledge_ids: 35
  n_d_m: 1.791564
  m_qwen_body_tokens: 24025
  m_synthetic_qwen_body_tokens: 4805
  m_knowledge_ids: 40
  m_d_m: 1.664932
  collection_met_cells: 21
  release_linked_source_floor_met_cells: 19
  required_cells: 34
artifacts:
  run_dir: knowledge/runs/run-i3149-domain-corpus-review
repro:
  branch: codex/parent-2750-issue-3149-primary
  command: >-
    .venv/bin/python -m scripts.analysis.review_domain_corpus
    --version curated-3146-v2-r1
    --pins knowledge/runs/run-i3149-domain-corpus-review/manifest-pins.json
    --round-dir review-round-1 measure --hub-cache "$TENNIS_VLM_HUB_CACHE"
parents:
- run-i3146-tennis-domain-corpus-curation
---

## Round 1 草稿

#3146 の独立レビューとして5つの manifest を照合した。124章節と48知識 ID があり、採用表は下記のとおり。採否・改修・再レビューを経てから親がコーパス版を判断する。pilot CPT と下流効果は未検証で、タスク全体の判断は維持する。 [manifest の固定値](../../runs/run-i3149-domain-corpus-review/manifest-pins.json) · [入力の整備記録](000003-run-i3146-tennis-domain-corpus-curation.md)

| 保存成果物からの計測 | N | M |
| --- | ---: | ---: |
| 自然文の行数／本文 token | 77／19,536 | 73／19,220 |
| 合成の行数／本文 token | 0／0 | 23／4,805 |
| 独立原資料群（合成の祖先群） | 17（0） | 17（15） |
| 知識 ID／本文 token | 35／19,536 | 40／24,025 |
| Qwen `D_m`（1,000本文 token 当たり） | 1.792 | 1.665 |
| subtype ラベルが付く競技×subtype | 14／26 | 14／26 |
| 閾値を満たすセルの出典リンク | 19／34 | 19／34 |
| 正規化完全重複の余分な行 | 0／77 | 0／96 |
| 近似・長一致候補 | 0 | 0 |
| 繰り返しの知識 ID リンク | 25／60 | 59／99 |
| 台帳に載る条件の保持 | 39／66 | 48／66 |
| 台帳に載る例外の保持 | 5／6 | 5／6 |

| 競技・言語 | N 行／本文 token | M 行／本文 token |
| --- | ---: | ---: |
| 硬式 en | 43／13,779 | 53／16,229 |
| 硬式 ja | 3／447 | 5／894 |
| ソフト en | 4／644 | 8／1,358 |
| ソフト ja | 27／4,666 | 30／5,544 |

収集時の34セルは充足21、版未確定5、不足8。硬式 `bounce` は採用本文に1原資料群、硬式の用具・コートは0群しか該当 locator が結び付かなかった。19セルも本文に定義・観測・対比が揃うかは審査対象になる。M の合成区画の38 ID 中、自然区画の35 ID と33 ID が重なる。リンクの繰り返しには対比や演習として有効な反復も含まれる。

固定標本の母集団は192件（自然抜粋77件・合成文115件）。固定48件は自然23・合成25で、Nに23件・Mに46件。不採用一覧118件には自然33・知識17・合成68がある。追加24件は残り262件から、採用3・除外4・保留14・混合構成3を選んだ。層は競技・言語・形態・採否、出典の適用範囲、境界、セル。各標本枠で該当3件以下の層は全数を採り、ソフトテニスの版未確認の5箇所と混合構成で落ちた3教材も抽出した。主張の出典は48箇所で、ケースと locator の組は92。固定標本の本文が改訂版で欠落した場合も分母に含める。

試行12件（自然6件・合成6件）を `corpus_curation` の隔離セッション2件に投入した。独立評定、採否の誤判定、分母台帳への対応、重大欠陥、正確性、教材8軸の評点は審査と一次資料照合の後に記録する。判定役の費用は試行と全件で集計する。統合担当のセッションの使用量は親CLIのターン終端証拠で別途記録する。

## 改修候補

### 1. 必要条件・例外を出典から先に採る（知識項目化・検査）

- 現行の保持率は採択済み知識台帳の66条件・6例外を分母にする。出典から知識項目に転記されなかった条件は、この分母からも抜ける。Min ら（2023）は文を原子的な主張に分けて出典による支持を評価し、Ru ら（2024）は根拠の回収と生成文の裏付けを別に評価した。両研究の判定値はテニスの学習効果を測った値ではない。 [FActScore](https://aclanthology.org/2023.emnlp-main.741/) · [RAGChecker](https://arxiv.org/abs/2408.08067)
- 例として、ソフトテニスの有効なサービスが受け手のパートナーに触れる場面を、直接触れる場合・正しいコートで1回バウンドした後に触れる場合・サービスが先にフォールトになる場合に分け、元の条文と照合する。候補台帳では各判断につながる出典箇所・必要条件・例外を先に記し、採用抜粋を対応付ける。 [JSTA審判委員会による2026年改訂要点 p.1](https://iwatesofttennis.sakura.ne.jp/site/wp-content/uploads/2026/02/ista_handbook_revision_2026_251025.pdf#page=1)
- 検査の優先度は、結論・判別根拠が変わる条件の欠落からとする。出典先行の棚卸しに手間がかかる。改修前後の固定標本の両方を同じ出典条件で点検し、既知の必要条件を欠いた本文が通る回帰例を追加する。対象の出典箇所と未確認数を残し、既知の条件で台帳から漏れる件数を0にする。

### 2. 観測された事実と軌道補間を区別する（収集・知識項目化・教材）

- 不足の硬式・ソフト `unknown` を対象とする。Du ら（2026）は硬式映像のボール・ラケット・人物を対象とした検出研究で、遮蔽と視点の制約を記す。本文は CC BY で、著者・出典を表示してテキストの利用を審査できる。小山・鍬田・齊藤（2023）§2 はソフトテニスの短い撮影例で身体遮蔽と軌道の推定を扱う。公開リポジトリでの掲載許諾を確認した。内部利用の可否は取得経路の規約・robotsを記録するまで保留する。両研究とも V4 分類は評価していない。 [Du らの原著](https://doi.org/10.1371/journal.pone.0335558) · [小山らの原著 p.29](https://kindai.repo.nii.ac.jp/record/23891/files/AA12315376-20230315-0029.pdf#page=1) · [近畿大学の公開と権利の説明](https://www.clib.kindai.ac.jp/repository.html)
- フォアハンドの接触前方向予測を接触判定に広げる説明から、球とラケットを直接確認できる例と、接触時に球が遮蔽され補間軌道だけを得た例を対にする。後者では映像上の根拠不足を示す。分類に使える直接の観測例が各競技で少なくとも1出典から得られ、V4の区別と短窓の保留条件が別々に説明できればセルを再判定する。資料の適用範囲を越える場合は不足を保持する。期待効果は遮蔽時の過確信の抑制で、保留が増える可能性がある。 [Jalali らの実験対象](https://doi.org/10.3389/fpsyg.2019.01969)

### 3. 規則の団体・版・試合方式を本文へ結ぶ（収集・抽出・教材）

- ソフトの版未確定5セルには、JSTA 2026-04-01改訂告知と審判委員会の改訂要点を使って、旧PDFを再掲しただけかを区別する。2026年改訂要点に明記された部分は候補にできる。改訂要点に載らないサービスレット・ネット結果・試合進行の公式定義は当該版の説明が必要。販売版は使用せず、連盟の該当版公開解説または利用許諾が得られるまでは保留する。改訂要点PDFも公開キーと内容の一致だけでは許可にならないため、利用条件・robotsを確認する。 [JSTA 審判・技術等級](https://jsta.or.jp/judge_tech/) · [公開PDF](https://jsta.or.jp/wp-content/uploads/2026/04/rule_match.pdf) · [改訂要点](https://iwatesofttennis.sakura.ne.jp/site/wp-content/uploads/2026/02/ista_handbook_revision_2026_251025.pdf)
- 硬式の `service_let`・`net_in`・`net_fault`・試合進行は、Tennis Canada の2026年版 Cases and Decisions を明示許諾の候補とする。同版の表紙は保存・複製に書面許可を求めている。協会独自の裁定例の利用許諾と適用範囲が得られる場合に限る。補助候補は UGA PEDB『Tennis』の Rules と Equipment の自著テキスト（CC BY 4.0。別ライセンス表示のある素材を除く）。公式の対象版とセルの必要条件を満たすかは別途照合する。USTA は個人利用に限定しており収集候補から外す。 [Tennis Canada 公式案内](https://www.tenniscanada.com/resources-hub/rules-of-the-court) · [2026年版の表紙](https://assets.tenniscanada.com/production/Rules-of-the-Court-2026.pdf#page=1) · [UGAの公開教材とライセンス](https://open.online.uga.edu/tennis/) · [USTA利用規約](https://www.usta.com/en/home/about-usta/who-we-are/national/usta-terms-of-use.html)
- たとえば「ネットに触れて正しい区画へ入ると打ち直し」の一文を、球が触れた物（帯・ネットと支柱等）、着地、先のフォールト、no-let 採用の有無を区別できるケースに改める。根拠のない方式は判断を留保する。方式を増やすほど教材は長くなる。各ケースで団体・施行版・条項・方式を二重照合し、対象範囲が揃うまでは現行の充足基準を維持する。結論が反転する例外の欠落を優先する。

### 4. 硬式の下手サーブと正面ボレーの境界例を追加する（収集・教材）

- ATP Tour（2026）の選手取材は硬式での下手サーブの実例を特定する候補。規約による個人利用制限があるので現行条件では収集対象外。利用許諾が得られる実演の別ルートを優先する。Tennis Canada の `LearnToPlay` の練習は一度バウンドさせるため、その教材には開始練習という範囲を付ける。硬式 `volley_center` は UGA PEDB の Volley と ITF Coaching & Sport Science Review のインパクト・短いスイングの解説を一次候補とし、前者は CC BY 4.0、後者は論文単位のライセンスと原図表の権利を確認する。標準打法の解説は正面ブロックの対照根拠に留める。 [ATPの選手取材](https://www.atptour.com/en/news/inside-the-underarm-serve-feature-may-2026) · [ATP利用規約](https://www.atptour.com/en/terms-and-conditions-app) · [Tennis Canada 指導課題](https://www.tenniscanada.com/wp-content/uploads/2020/02/LearnToPlay_ENG.pdf#page=30) · [UGA Volley](https://open.online.uga.edu/tennis/chapter/volley/) · [打点と準備の解説](https://www.itfcoachingreview.com/index.php/journal/article/download/405/1421#page=5)
- 低い打点だけを使う判定例を、ポイント開始・自分で放した球・地面より先の接触を確認できる下手サーブ、低いラリー打球、ワンバウンドの開始練習に分ける。正面ボレーは、着地前の正面での短い当て方、フォア側・バック側、利き手や体幹が遮蔽された場合を対比させる。露出・視点による誤分類の減少を期待する。用途に合う具体例が各セル1件以上の適格な資料で確認できなければ不足を維持する。

### 5. 本文の出典セルと反復を確認する（検査・release）

- 現行の収集セル21と学習本文への出典リンク19の差を回帰で追う。硬式 `bounce` と用具・コートは保存済み選定の該当 locator と採用範囲を照合する。出典リンクがあり、本文でも成立条件と観測上の対比を確認できる例を数える。同じ原典に由来する資料は1群とし、評価用出典の隔離を維持する。代替例を追加すると token が増え、密度は下がり得る。必要出典数と本文の根拠を保てることを受入条件とする。 [言語データの出典・範囲の報告](https://aclanthology.org/Q18-1041/)
- 合成文の短い言い換えを重ねる代わりに、同じ知識IDでも観測条件を1点変えた対比例を優先する。Lee ら（2022）の語句重複削減は反復検査の根拠になる。Gururangan ら（2020）の DAPT は文章タスクでの適応効果を測っており、今回の映像分類への移転と混合比は未確認である。変更多寡は同じ標本、同じ Qwen token 設定、同じ source group 判定で比較する。出典のない水増しと欠落の両方を検出するため、ID・語句の反復、条件保持、希少セル、教材評点を併記する。 [Lee ら](https://aclanthology.org/2022.acl-long.577/) · [Gururangan ら](https://aclanthology.org/2020.acl-main.740/)

二重監査では同一モデルの独立セッションを使うため、判断の相関は残る。専門家でも映像条件や項目により評定一致が変わる。試行では一致件数と評価値の組合せを保存し、資料不足による未確認件数を併記する。今回の5ゲートと8軸を採点時の基準とする。後続で rubric を変える場合は、改修後の評定を見る前に基準を固定し、旧版の同じ標本・取得済み証拠にも新基準を適用する。 [Wood らの評定研究](https://doi.org/10.1080/02640414.2023.2298102) · [Stureborg らのLLM評定研究](https://arxiv.org/abs/2405.01724)
