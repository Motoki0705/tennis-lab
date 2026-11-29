# #2937 Autoの状態機械ポイント（Meiji v5、69クリップ、CPU）

#2753の状態機械（`point-outcome-v3/s4_geometry.v2`）を、Auto ingestのrule streamとして接続した。推定したポイント行を `point_outcome_predictions` に保存し、統計エンジンへ渡している。今回は段階Aにあたる。クリップ境界をoracleとした完全評価に加え、未分割動画向けの `observed` 境界を実データで確認し、段階BのGPU見積もりを作成した。GPU推論は実行していない。

## 固定条件

| 項目 | 値 |
|---|---|
| コード | `5b9be1a74`（実行中にsrcの変更なし。最終HEADとの差は `stored.py` の型エイリアスだけ） |
| Autoの入力 | multiview-v5 `50851e22…c830e7`、69クリップ、59.94 fps |
| auto_linkのsidecar | C2（#2935）の出力。links pin `960d652c…1ab5c8` |
| 試合設定 | [match-settings.json](match-settings.json)。ソフトテニス9ゲーム、ダブルス、初期0-0、先サーブA、`team_a_court_side: 1` |
| 参照 | V4 `8e012944…` の注釈と `projects.json` `950cf57e…`、終了原因GT v1 `6e95776e…`。既存の `ground_truth.py` で読み込む |
| サーブの照合窓 | ±0.425 s（再開間隔0.85 sの半分） |

Autoの経路は `projects.json`、終了原因GT、注釈行を読まない。評価器（`evaluate-stored`）は、統計生成と同じGT-freeのexport範囲から、保存済みの予測を読み出す。そのうえでV4の参照と突き合わせる。参照はtrain 47、val 11、test 11の固定splitを使い、閾値はどのsplitでも調整していない。observedの4.0 s区切りも、実データを見る前に設計値として固定した。

再現は [repro.sh](repro.sh)、セル比較は [compare.py](compare.py)、指標の集約は [summarize.py](summarize.py) で行う。

## 部品精度（oracleクリップ境界）

全文は [evaluation-oracle.json](evaluation-oracle.json)、集約は [metrics.json](metrics.json) にある。率は判定数/参照数、括弧内は判定のうちの正解数を示す。

| 部品 | train | val | test | 全体 |
|---|---|---|---|---|
| 開始サーブ検出 | 46/47 | 10/11 | 10/11 | 66/69（誤差の中央値1、p90 2、最大5 frame） |
| GT終了frameが点の区間内 | 34/37 | 5/9 | 10/10 | 49/56 |
| サーブ試行のrecall（precision） | 53/60（1.0） | 13/18（1.0） | 14/16（1.0） | 80/94＝.851（1.0） |
| サーブ番号 | 48/50（47） | 11/15（11） | 12/13（12） | 71/78（70） |
| in/fault/let | 40/51（37） | 8/15（7） | 9/13（9） | 57/79（53） |
| fault原因 | 2/2（2） | 1/2（1） | 2/2（2） | 5/6（5） |
| サーバー側 | 46/47（46） | 10/11（10） | 10/11（10） | 66/69（66） |
| 勝者側 | 24/47（24） | 6/11（6） | 2/11（2） | 32/69（32） |
| 終了原因 | 23/41（22）、F1 .612 | 6/11（6）、F1 .605 | 1/10（1）、F1 .125 | 30/62（29）、F1 .589 |
| 終了frame誤差（中央値/p90/最大） | 1/2/49 | 1.5/5.5/9 | 0/0/0 | 1/2.1/49 |

- 試行結果のラベル別（全体）: inはtp 48・fp 2・fn 21、faultはtp 5・fp 2・fn 1、letはtp 0・fn 4。
- 勝者を保留した理由（全体）:
  - `contact_side_unknown` 14
  - `intercepted_before_bounce` 7
  - `no_decisive_contact` 4
  - `terminal_landing_followed_by_contact` 4
  - `same_side_or_unresolved_consecutive_contacts` 3
  - その他（各1）5件
- 原因の誤りは1件（clip_046）。GTのotherを `unreturned` と判定した。
- 高信頼GTの58点では、勝者が29判定で全正解、原因が27/28正解だった。
- 保存した予測から得た値は、#2753 v3の `auto_events` 評価と全体・testとも一致した（勝者32/69とtest 2/11、原因F1 .589とtest .125、原因誤確定1/30、終了frame誤差1/2.1/49）。(B) の得点後一致P0/P1/P2も1/7/32点で同じだった。保存と読み出しで判定は変わっていない。

### チームの写像

S3の組とC2のauto_link（`team_a_court_side: 1`）で、側をA/Bへ写像した。

| 事実 | 正解 | 側が未判定 | 側の誤り | 組の不在（`court_pair_unresolved`） |
|---|---|---|---|---|
| サーブ側チーム | 63 | 3 | 0 | 3 |
| 得点チーム | 29 | 37 | 0 | 3 |

C2の検証用設定（`team_a_court_side: -1`）で同じ入力を流すと、側は合っていても63/63が `pair_mapping_wrong` になった。C2はこの値を、A/Bの名前を区別しない仮置きとして使っていた。実際の試合では、先サーブのAが+1側からサーブしている。設定がチームの事実以外に影響しないことも確かめた。点・試行・原因・セルの状態は、2つの設定で一致した。

## observed境界（未分割動画の設計確認）

全文は [evaluation-observed.json](evaluation-observed.json) にある。区間はframe 0から始まる。4.0 s以上ショットがない後のサーブ候補で新しい区間を開き、1st faultやletで終わる区間は同じ側の次の区間へ連結する。

- 1クリップあたりの点数は、1点が60本、2点が9本だった。
  - 2点になった9本: clip_002、012、022、034、035、039、047、048、049
  - 区間の連結（merged）は0件だった。
- 2点になった9本では、主点（GTの初回サーブを含む区間）の終端がGTの終了frameより前にある。2つ目の区間はラリーの途中から始まっている。
  - 観測: 区切りの規則から、ラリー中に4.0 s以上ショットが検出されず、その後の打球がサーブ候補の幾何条件を満たしたことになる。
  - 仮説: ショットの検出漏れと、ベースライン付近のストロークがサーブ候補と判定されることが重なっている。
- GT終了frameが主点の区間内にあるのは43/56（oracleは49/56）。
- サーブ試行のrecallは86/94＝.915、precisionは1.0。
  - サーブ番号は72判定で71正解、in/fault/letは63判定で59正解。
  - 得点チームの正解は26。
- `point.played_count` は78/78で、状態は `complete` になった。実際は69点なので、過分割の誤りがそのまま点数とすべての分母へ伝わる。

### 過分割の修正（段階B、`7eb80aced`、`analytics.point_rule.v2`）

修正の設計と閾値の確認は、train/valの58本だけで行った。過分割した8本（train 4、val 4）を調べると、2つ目の区間はどれも、faultかletの4.8〜7.0 s後に打たれた2ndサーブかletのやり直しだった。サーバーのエンドとサービスコートは、前の区間と同じだった。一方、同じエンドから続く別の点では、サービスコートが必ず替わっていた。そこで、勝者が決まっていない点の後で、同じエンド・同じサービスコートからサーブが打たれたら、新しい区間を開かずに同じ点として続けるようにした。4.0 sの区切りと他の閾値は変えていない。

修正後に同じ入力で再実行した結果は [evaluation-observed-v2.json](evaluation-observed-v2.json) にある（[repro.sh](repro.sh) を `7eb80aced` 以降のコードで実行）。

- 69本すべてが1点になった。連結は9件（train 4、val 4、test 1）。
- `point.played_count` は69/69で、状態は `complete` になった（修正前は78/78）。
- observedの点の行は、69本すべてでoracleの行と全項目が一致した。比べた項目は、主点の範囲、サーブ側チーム、得点チーム、終了原因、GT終了frameが点の区間内か、開始サーブのframe、サーブ試行、サーバー側。
  - GT終了frameが点の区間内にあるのは49/56（oracleと同じ、修正前43/56）。
  - サーブ試行のrecallは80/94＝.851（oracleと同じ、修正前.915）。減った6件は、すべて過分割していた本（clip_012、022、035、039、048、049）にある。修正前は、2つ目の区間の開始サーブとして、点の途中の試行を新しい点の1stサーブと照合していた。修正後は、oracleと同じく点の途中の試行として検出されない。
- testの1本（連結1件）も、train/valで決めた規則のまま1点になった。

## 下流への誤差伝播（C5向け）

[comparison.json](comparison.json) は次の4つのセルを比較している。

- C2のAuto
- C3のAuto（側は-1のまま）
- C3のAuto（側は+1）
- C2のGT統計

| run | セル数 | complete | partial | unavailable |
|---|---|---|---|---|
| C2 Auto | 1,260 | 0 | 8 | 1,252 |
| C3 Auto（oracle、+1） | 1,398 | 2 | 108 | 1,288 |
| GT | 1,358 | 43 | 313 | 1,002 |

C2→C3の遷移は、同じ設定で比べた。

- unavailable→partialが100、unavailable→completeが2、partial→partialが8だった。
- C3だけにあるセルは138。

C3 Autoのセルは、推定の種類がすべて `reference` になっている。得点を必要とする指標は、`score_reconstruction_unavailable` で出さない（得点の再構成はC4 #2938の範囲）。

| 部品の誤差 | 影響するセル | 観測値（Auto vs GT、チームA/B） |
|---|---|---|
| 勝者の保留（勝者側の判定32/69）と、組の不在3件 | `point.win_rate`、`serve.point_win_rate`、`return.point_win_rate` | 分母は29点。`win_rate` はA .483、B .517（GTは.464、.536）。`serve.point_win_rate` はA .529、B .583（GTは.407、.500）。`return.point_win_rate` はA .417、B .471（GTは.500、.593）。 |
| 原因の保留（原因の判定30/62） | `point.terminal_cause_count`、`serve.ace_rate`、`serve.double_fault_rate` | 原因付きの失点は各チーム14。GTモードの統計には原因の確認経路がないので、比較は凍結GTのラベル別F1で行う。 |
| letの未検出（0/4）とinの保留（fn 21） | `serve.first_in_rate`、`serve.first_point_win_rate`、`serve.second_point_win_rate` | `first_in_rate` はA 14/18、B 26/35。GTモードではunavailable。 |
| observedでの過分割9本 | `point.played_count` と全分母 | 78点（実際は69点） |
| S2の接触数（C2から変化なし） | `shot.count` | A 157、B 181（GTは116、135） |

- 観測: 勝者を判定できた29点の比率は、GTの69点の比率から最大0.12離れていた（`serve.point_win_rate` Aと `return.point_win_rate` B）。
- 仮説: どの点で勝者を判定できるかは終わり方（ネット・バウンドの有無）に依存し、判定できた点が無作為な部分集合になっていない可能性がある。C5で、判定可能性による偏りの補正や区間推定を設計するための材料になる。
- 採点連鎖: (A) は、確定した勝者で69/69点の得点後が一致した（#2753の参照として記録）。(B/auto_events) は連鎖が完了しなかった。採点はC4で扱う。

## 計算時間（CPU、単一プロセス）

| 工程 | oracle | observed |
|---|---|---|
| Auto ingest（状態機械と保存を含む） | 18 s | 16 s |
| 統計生成 | 12 s | 12 s |
| 保存済み予測の評価 | 9 s | 5 s |

これは初回実行で、GT系の工程と重ならずに走ったときの値。+1側での再実行はGTの工程と並行して走ったため、ingestに39〜63 sかかった。GT ingest、hitter、geometry、identity、統計は、それぞれ164、162、102、31、11 sだった。

## 段階B: 未分割の `video_000` の見積もり

前提:
- 動画は4台で、各約1,980 s（1080p、59.94 fps、約118.5〜118.9k frame）。
- 69クリップは計771 s・46,228 frameで、全体の約39%。Aの連鎖が完全なので、全ポイントを含む。
- 全長への倍率は118.7k/46,228≈2.57（線形に伸びると仮定）。

実測の出典:
- 人物（TRT FP16、ボールなし、69クリップ）: 43,858 s（[i2363](../../nodes/tennis_scene/000083-run-i2363-trt-player-video.md)）。うちDINOが19.1k s。
- ボール2D: 184,912カメラframeで2,841 s（[node 112](../../nodes/tennis_scene/000112-run-i2741-meiji-ball-evidence.md)）
- ボール3D: 1,132 s（[node 105](../../nodes/tennis_scene/000105-run-meiji-external-ball-20261124.md)）
- 3D追跡からの身体復元: 4,541 s（[node 106](../../nodes/tennis_scene/000106-run-meiji-multiview-scene.md)）
- 身体配置のCPU再実行: 2,172 s（[node 113](../../nodes/tennis_scene/000113-run-meiji-body-placement-diagnosis.md)）
- v5のクリップ成果物: 86 GB

標準pipelineは2,048 sampled frame（約4,096 frame≈68 s）を超えると `clip_too_long` で停止する（[node 47](../../nodes/tennis_scene/000047-run-frame-sampling-limit-20261117.md)）。そのため、どの案も全長を1シーンとしては処理できない。

| 案 | 段階 | 範囲 | GPU | CPU | 保存容量 | 入力 | 再試行単位 |
|---|---|---|---|---|---|---|---|
| B1 全長を固定長チャンクで処理 | 約68 sのチャンク約29本に既存pipelineを適用し、C3 observedを全長に適用する | 全frame | 約33 h（人物31.3 h、ボール2D 2.0 h）と、身体復元3.2 h | 約2.4 h（ボール3D 0.8 h、配置1.6 h） | 約221 GB | 4本の全長動画とv5 recipe | チャンク。点がチャンクを跨ぐと、クリップ間ID連結による縫合が要る |
| **B2 ボール先行の2段（推奨）** | (1) 全長でボール2D→3Dを求め、ボールが連続して動く区間にサーブの前置き0.5 sを付けて窓を作る。(2) 窓ごとに既存のv5 recipeを走らせ、C3 observedで点に分ける | ボールは全frame、人物は窓のみ（約39〜47%） | 約14〜17 h（ボール2D 2.0 h、人物12〜15 h）と、身体復元1.3〜1.5 h | 約1.5 h（ボール3D 0.8 h、配置0.6〜0.7 h） | 約86〜103 GB | 4本の全長動画とv5 recipe。窓の閾値はtrain/valで決める | 窓。v5の契約とC3 observedをそのまま再利用できる |
| B3 人物先行 | 全長でDINOを走らせ、選手の配置から窓を作り、残りの人物・身体処理を窓で行う | 検出は全frame、それ以外は窓 | 約21 h（DINOの全長分13.6 h、窓での残り6.9 h）と、身体復元1.3 h | 約1.5 h | B2と同程度 | 4本の全長動画。サーブ姿勢の窓を出す検出器はまだない | 窓 |

推奨はB2。理由は次のとおり。
- GPU時間がB1の約半分で済む。
- 人物の処理範囲が現行のクリップ相当なので、v5の成果物の契約、69クリップで完走したrecipe、C3のobserved経路を変えずに使える。
- 窓単位で再試行できる。
- B3は、存在しない窓検出器を前提にしており、時間もB2より長い。

未確認の事項:
- ボール窓がサーブの前置きを含めて全ポイントを覆うか（recall）
- 線形倍率が成り立つか
- i2363（TRT、ボールなし、14本停止）とv5 recipe（69本完走）の差
- カメラ間の長さの差（最大約7 s）と同期
- 保存容量が倍率どおりに伸びるか
- 窓の中でのobserved過分割（69クリップで9本）

C3の状態機械は、69クリップで1分未満なので、全長でも律速にならない。

## 限界

- 評価は1試合・69点。終了原因GTの69点のうち68点はAI由来（#2753）。
- 境界の完全評価はoracleクリップ境界による。observedはクリップ内での設計確認で、未分割の全長動画は処理していない。
- GTモードの統計は、終了原因やサーブ結果の一部セルがunavailableなので、Auto値の正否は凍結GTの部品評価で見る。
- チームの側は、試合設定として与えた値に依存する。誤った値を与えると、事実全体が反転する。
