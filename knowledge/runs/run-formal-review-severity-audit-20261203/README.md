# 正式レビューの深刻度とマージ停止の監査

[#3259](https://github.com/Motoki0705/tennis-lab/issues/3259) の G を調べた。深刻度とマージ停止を分ける方式を、既存のレビュー結果を使った比較と並行記録から段階的に試すことを推奨する。自動マージに適用する判断には、独立した再判定と重大欠陥の検出試験が必要になる。

## 現行方式と履歴

調査開始時のmainは `47593f914101d0d3266cf0983eb0c24bb27f79a8`。取得し直した `53ebee109967aca971e0b2e60c2c83560527f465` までのレビュー実装と親のレビュー手順を比較し、分析対象に差分がないことを確かめた。スキーマは `approve` と `major` の二択で、指摘は該当PR・題名・本文を持つ。プロンプトはマージを止める項目だけを求め、確認できないコードや受入条件も `major` に入れるよう指示する。CIログや隔離実行が使えない場合は、他の証拠を使って確認する。出力パーサーは対象PRとverdict・指摘の整合を検証する。ランナーが正常に終了し、照合と回収が済んだ出力に `reviewed_heads` を付けて保存する。PRコメントは表示用のコピーである。 [スキーマ](../../../.agents/ops/review/result_schema.json) [プロンプト](../../../.agents/ops/review/prompt_template.md) [パーサー](../../../.agents/ops/review/parent_review_policy.py) [保存と公開](../../../.agents/ops/review/parent_review_impl.py)

`major` が1件以上あれば進行全体が `parent_wait` になる。親は全件を照合し、修正や対象外の理由を `merge-continue` の自由文に残す。controllerは影響するPRの選択と実行根拠を照合し、自由文を `major_repaired` に保存する。指摘ごとの採否や停止解除の根拠は自由文に依存する。修正後は現HEADのPython CIと依存・権限・停止指定・マージ可否を照合する。有効判定は通常1回で確定し、同じ結果の再利用・回復と、入力の結び直しによる別ラウンドを区別する。記録専用マージは、現HEADに対応するKnowledge CIの証拠と親の受入確認を使う。今回のGitHub API照会では、mainのbranch protectionが404、適用rulesが空配列だった。ここで調べた停止は親CLI経由の挙動である。 [親の手順](../../../.agents/skills/parent-session/references/review.md) [進行状態](../../../.agents/ops/review/progression.py) [マージ直前の照合](../../../.agents/ops/review/progression_backend.py) [記録専用経路](../../../.agents/ops/review/knowledge_progression.py)

| 版 | 判定と関門 |
| --- | --- |
| 10月12日のPR単位の自動レビュー | `blocker/major/minor/nit` と `approve/request_changes/comment` を使用。軽微な指摘は `comment` でマージを進められ、追補Issueへ引き継いだ。 [移行コミット](https://github.com/Motoki0705/tennis-lab/commit/4f6890653e4091b2ce165f53bd11076dbab8c2e3) |
| 10月15日のPR単位の自動レビュー | 指摘を停止が必要な2段階に絞り、軽微指摘の追補起票を廃止した。 [移行コミット](https://github.com/Motoki0705/tennis-lab/commit/92ae5d3b2e5e79aecde6d40a3f8e88788ebf90ae) |
| 10月18日以降の明示依頼型の親レビュー | `blocker/major` の区分を持ち、確認不能はPR別の `not_reviewed` と総合 `incomplete` にした。個別指摘の解決receiptを残せた。 [当時のプロンプト](https://github.com/Motoki0705/tennis-lab/blob/12c79e990311aadcbacc5c59e9d6c255570253d7/.agents/ops/review/prompt_template.md) |
| 11月16日以降の大局レビューとマージ進行 | 確認不能を `major` 側へ移し、形式を `approve/major` とした。11月18日の変更で正式判定を1回に固定し、親が修正を照合して継続する手順を明示した。 [自動進行](https://github.com/Motoki0705/tennis-lab/commit/f5d63d7f933f51d1a67d8fd52189bc3ad3ea9fa5) [判定回数の変更](https://github.com/Motoki0705/tennis-lab/commit/b0e08cd606e010375b0d6446adc5b4a90a2d6a67) |

10月のPR単位の結果175ファイルにある359件は blocker 3、major 122、minor 128、nit 106だった。majorだけなら122/359、停止対象の2段階で125/359。現在は報告対象を止める指摘に限定している。母集団、報告指示、対象やモデルが異なるため、割合の差から方式切替の効果は測れない。 [元記録の集計](source.json)

## 分母と計測範囲

2026年11月15日 00:00 JSTから、12月3日12:38:56 JSTに採取した時点までを含む。正式な完了時刻はランナーの終了時刻 `finished_at` とした。対象レビューのrequest、進行stateとラウンドの保存結果を照合した。PRが複数のレビューは1回として数え、サイズはそのPR群の変更行数の和とした。指摘は保存された順序で1件ずつ数えた。同じPRや同じ問題が別ラウンドに現れた場合は別のレビュー観測になる。

- **当初の158回を再現**。当初の `revs.json` とレビュー終了時刻で確かめた包含集合が一致し、140回のmajorに481件あった。複数PRを束ねた3回を含み、対応するPRは162件。145回が実効GPT-6.2 Sol・xhigh。除外64件の内訳は記録専用マージ45、マージ後確認18、有効結果のない正式レビュー1だった。旧符号ファイルと指摘数を照合すると Y 82、P 344、N 55。Yは初回の停止必要判定で、Yのあるレビューは54/158回だった。 [集計表](tables.md)
- **取得時点の全有効結果**。進行229件から得た最新結果は163回（major 144、491指摘）。進行の履歴に有効な旧ラウンド8回（すべてmajor、26指摘）があった。11月15〜16日の明示依頼型の旧CLIにも独立した41回（`request_changes` 25、指摘45）があり、失敗5と過去結果を再利用した承認1を除外した。合計212回・199 PR・562指摘。後から別の有効判定が記録されたレビュー・PR組は22。旧CLIと現行の停止率は報告形式・時期・案件の選び方の影響を受ける。 [分析用のレビュー行](reviews.jsonl) [除外内訳](source.json)
- **サイズの訂正**。当初のPRメタデータで再計算するとレポートと同じ分子で、6/16、20/23、114/**119** だった。報告本文の121は保存した同じ分類から再現せず、PR単位に展開した場合も分母は123。各レビューの指定分岐点からレビュー対象HEADを比較し直すと、11/21、33/36、96/101となった。修正やマージ後の差分を混ぜると説明変数に結果が入る。 [サイズ別の比較](tables.md#レビューした版の差分行数)
- **種別、採否、実行の記録**。当初の研究47/95と運用7/45は、majorになったレビューのうちYが1件以上ある数。approveを含めた当初の手動種別の分母は107と51。今回の種別は、運用パスか研究パス・関連Issueラベルかで判定し、両方ならmixedを置いた。元の親自由文135回は463件の指摘を含む。採否を明示した文言の抽出では採用193、部分採用1、非採用1、判読不能・記載なし286。現在の記録を使っても、元報告の465/476を明示採否としては再現できなかった。標本の親対応は本文を読み直したが、全体の採用率や指摘の妥当率への外挿はできない。レビュアーの実行検証の自己申告は先頭表記で261/481件だった。 [種別とモデルの集計](tables.md#当初の対象158回)
- **遅延とCI**。GitHubのマージ時刻との差の中央値は、当初のmajorで62.03分（144 PR）、approveで9.99分（18 PR）。完了後に作成された `CI` workflow runは208対3、同runの再実行は17対0。ランナー実行時間の中央値は6.29分。入力291.8万、cache read273.9万、出力1.41万が中央値。PRの規模、CI・依存待ち、担当の待機が交絡する。修正だけの工数と、その費用が消えるかは未確認。 [実行時間とトークン](tables.md#レビュー実行時間とトークン)

[#3197](https://github.com/Motoki0705/tennis-lab/pull/3197) では有効な正式ラウンドを1回、終了後のCI runを1回確認した。レビュー終了からマージは349分だった。有効判定を2回行ったというIssue報告は、進行の保存結果とPRの正式レビュー表示からは確認できなかった。#3101の初期3 PRは有効な正式ラウンド各1回でmajor 4、5、8件。終了からマージは順に69、73、391分、終了後のCI runは2、2、1回。時間は修正の実作業、再検証、起動・通知待ちの混合である。 [#3197の正式レビュー](https://github.com/Motoki0705/tennis-lab/pull/3197#issuecomment-7337433718) [#3205](https://github.com/Motoki0705/tennis-lab/pull/3205) [#3212](https://github.com/Motoki0705/tennis-lab/pull/3212) [#3219](https://github.com/Motoki0705/tennis-lab/pull/3219) [#3101](https://github.com/Motoki0705/tennis-lab/issues/3101)

## 指摘の再判定

当初の158回を、レビュー時の規模×種類×verdictで層化した。各層から公開PR番号とラウンドのハッシュ順にmajor最大2回、approve最大1回を選び、指定7例と #2702・#3101 の事例および論文の2例を加えた。39回の102指摘について、レビュー時のHEAD、記載されたコード経路と再現結果、受入条件、修正差分や親の対応を読んだ。証拠の再実行や第二判定者は使っていない。残り460件には題名の語句から一次分類を付け、具体的影響を判断できない指摘は `unresolved` とした。approveの7回には保存指摘がないため、観測済み指摘の関門比較にだけ使った。 [各レビューの比較元とHEAD](reviews.jsonl) [全指摘の分類](findings.csv) [102件の判定理由](adjudications.csv)

| 深刻度 | 判定に使った条件 |
| --- | --- |
| blocker | 重大なデータ損失・破損、権限境界越え、主要運用全体の停止。稀な中断でも影響が大きく回復が困難なら該当。 |
| major | 本来の利用経路・主要な受入・研究の妥当性や来歴を損なう。現在の配置と対象入力、下流の使い方を確認する。 |
| minor | 実在するが曝露・影響が限定され回復できる。主な保証が実装で成立する場合のテストの検出力不足を含む。 |
| nit | 記載やスタイルなど、動作・研究の結論・正式な受入への影響が確認できない改善。 |
| 根拠不足 | 重要な保証を判定するための受入証拠がない状態。関門は保留し、欠陥の深刻度は根拠を得てから付ける。 |

例示7件では、#2334の選定データ混入と#2827の勝者反転をmajor、#3180の読取範囲の制約欠如をblockerとした。#2372の送信前通知喪失は容量の起動拒否が動くためminor。#3094の旧Supervisorと継承環境の組合せは、限定条件でも未移行の共有DBのまま世代が切り替わるためmajor。#3038の変異検出不足と#2226の不要な再計算はminor。#2888は依存境界を機械検出する検査自体が受入条件なのでmajorを維持した。 [#2334](https://github.com/Motoki0705/tennis-lab/pull/2334) [#2827](https://github.com/Motoki0705/tennis-lab/pull/2827) [#3180](https://github.com/Motoki0705/tennis-lab/pull/3180) [#2372](https://github.com/Motoki0705/tennis-lab/pull/2372) [#3094](https://github.com/Motoki0705/tennis-lab/pull/3094) [#3038](https://github.com/Motoki0705/tennis-lab/pull/3038) [#2226](https://github.com/Motoki0705/tennis-lab/pull/2226) [#2888の受入条件](https://github.com/Motoki0705/tennis-lab/issues/2789)

## 方式の比較

- **現行の二択**。標本39回のうち32回を停止し、今回停止不要とした14回のうち7回を止める。今回停止が必要と判定した25回はすべて留まる。親との逐次往復で吟味できる一方、保存形式は欠陥、根拠不足、採用した範囲を表に出しにくい。
- **深刻度と停止理由を別に記録**。今回の判定を同じ指摘に適用すると25回を停止し、重大欠陥81件と重要な根拠不足2件を保留できる。これは標本に付けた判定の再適用である。新プロンプトの欠陥検出能力やマージ所要の改善は未測定。初回コードのYだけを停止と置くと一致は30/102件で、Pと分類された72件中66件にも停止理由があった。Yの17%を通過範囲の根拠とするには、追加の独立判定が必要になる。
- **規模・変更パスで停止を緩和**。比較用の規則はblockerと根拠不足を常に止め、majorはレビュー差分が1,000行以上か、権限・評価・来歴関連として登録したパスの場合だけ止める。標本では停止が21回に減る一方、停止すべき25回中4回の停止を落とす。論文の評価分母、独立checkoutの組版、構造整理の受入、配布資産の信頼済みハッシュが小規模やパス条件の外にあった。リスク分類は検証を追加する目的で使える。自動的に深刻度を下げる用途は見送る。 [#2727](https://github.com/Motoki0705/tennis-lab/pull/2727) [#2640](https://github.com/Motoki0705/tennis-lab/pull/2640) [#3100](https://github.com/Motoki0705/tennis-lab/pull/3100)

現行でも範囲外や既存不具合を先送りした記録がある。標本内の延期2件のうち、#3219の通知引継ぎは既存挙動として第5段階 #3204へ移され、#3285の実装と確認まで辿れた。#2673は受入をmultiviewに限定し、先に入った変更によるevent互換の不成立を別件とした。公開記録で具体的な追跡先までは確認できなかった。関門が既に保護していた他の保証や、既存不具合を対象外とする判断は、個別に証拠と履歴を残す必要がある。 [#3204](https://github.com/Motoki0705/tennis-lab/issues/3204) [#3285](https://github.com/Motoki0705/tennis-lab/pull/3285) [#2672](https://github.com/Motoki0705/tennis-lab/issues/2672)

**修正量と防御の複雑化**。#2372の修正では実装が398行純増し、変更Pythonの条件式・分岐は47増えた。修正には容量拒否後の復旧と通知再送が混ざる。#3094は実装333行純増およびPythonの分岐5増で、実際に再現された旧世代の書き込みを含む。#3219は実装279行純増および分岐43増で、誤配送と誤解除の防止も含む。一方、#3030・#3034・#3038の対象修正はテストのみであり、実装の分岐は増えていない。#3197では2ファイルの来歴修正で解決した。修正が増えたことは観測できたが、指摘別に追加した分岐数・実装後の障害発生率・親と作成者の実工数は未確認。限定条件の防御が過剰である、またはその追加が回帰を増やしたという因果は判定できない。 [修正差分の比較](tables.md#修正前後の差分)

## 部分採用の提案

最初は候補判定を並行記録し、現行関門で運用する。既存の固定7ケースの評価では両モデルが既知major 9件中3件を見逃した。この監査は既に見つかった指摘を再判定したため、未発見の重大欠陥の評価には固定した別の正解集合が必要になる。独立判定の追加実行と関門の本適用は意思決定を経て行う。 [既存の固定ケースと正解](../../../.agents/ops/review/evaluation/README.ja.md) [モデル別の親判定](../../nodes/review_evaluation/000015-group-i1863-review-model-comparison-20261111.md)

| 変更箇所 | 変更と検証 |
| --- | --- |
| スキーマ、プロンプト | 出力版、指摘IDと対象PR、コード経路・発生条件・影響、実行／静的根拠、欠陥の深刻度、停止判断と判断理由を記録する。確認不能はどの保証と観測が不足するかを専用項目に記録する。固定ケースで未確認だけの結果、影響が軽い実在欠陥、再現のある重大欠陥を区別する。 |
| パーサーと保存 | 旧形式と新形式を明示的に読む。新形式は重複・未知の版・対象外PR・欠落を拒否し、新しい総合判定を指摘と重要な根拠不足から導出する。修正や結び直し時にreviewed HEAD、現HEAD、比較元、実行根拠、世代を照合する。正常完了・出力来歴・回収の検査を復旧でも適用する。 |
| 親の対応手順 | 各項目に採用・部分採用・反証・延期を記録する。修正commitと固有の回帰を重大項目に関連付ける。重要な未確認は根拠を追記するか、受入を変更する権限者に委ねる。深刻度を下げる場合は元の判定と反証を保存し、権限・損失・研究の妥当性に関する不一致は独立確認を求める。 |
| merge controller、旧形式互換 | 未解決の重大項目または重要な根拠不足で止める。minor/nitのみでは現HEADのCI・依存・マージ権限を満たせば進む。延期として処理する項目は追跡先を保存する。旧形式のmajorは停止として扱い、旧approveは同じ版・保存済みHEAD・承認来歴が有効な場合に限り従来の進行に使う。開始済みcontrollerと再起動・旧ラウンド・担当移動を互換試験に含める。異常終了・不完全JSON・旧状態の誤変換で重大が通らないことを確認する。表示コピー、通知、状態表示、判断ログにも同じ項目IDと対応を渡す。 |

現行の回帰から `test_major_requires_explicit_continue_without_restarting_review`、`test_ci_and_conflict_repairs_change_head_without_rereview_or_resolve`、`test_saved_terminal_review_recovers_after_controller_error`、`test_dispatcher_major_continuation_rebinds_same_worker_then_merges` を再利用する。新しいケースでは、重大項目の未解決と解決証拠の不足で確実に停止すること、minor/nitだけで他条件が揃えば一度だけ進むこと、延期先への追跡と関連PRの対象範囲をE2Eで確認する。失敗やレビュー版の違いと、別HEADのCI成功・別世代の承認・不一致の保存出力を組み合わせて拒否を検証する。 [進行と修正のテスト](../../../tests/e2e/agents_ops/test_merge_progression.py) [保存結果の復旧テスト](../../../tests/e2e/agents_ops/test_progression_cli.py) [手動・自律経路の回帰](../../../tests/e2e/agents_ops/test_progression_regressions.py)

導入判断では重大既知ケースの停止と独立再判定の一致を優先する。同じHEAD・diff・証拠に対する比較で、見逃し・過剰停止・延期の追跡、修正ターン数・CI回数・待機時間を測る。研究と運用を別に集計する。変更前の指摘を見ていない判定者と、既存の固定ケース以外からのholdoutで、新方式の未発見欠陥も調べる。初期は既存関門の結果をそのまま使い、結果と人間の合意を揃えてから本適用を判断する。

### 人間が決める項目

| 判断 | 選択肢と推奨 |
| --- | --- |
| 深刻度の定義 | 現行のmajor一本、または4段階と根拠不足の独立状態。後者を推奨。重大な越権やデータ損失、研究の受入違反を含め、発生頻度で機械的に格下げしない。 |
| マージの停止基準 | すべての指摘で止める、重大・重要根拠不足で止める、規模やパスで免除する。重大・重要根拠不足で止める案を並行記録から検討する。実リスクに応じた追加の照合は選べる。 |
| 延期の管理先 | 自由文、既存Issueへのひも付け、指摘ごとの新規Issue。既存Issueまたは担当・範囲を記す追補Issueにひも付け、進行stateに指摘IDと対応を保存する案を推奨。nitは記録と対応判断で扱い、不要な追補起票を避ける。 |

### 外部の先行例

- GoogleのEngineering Practicesは必須の修正と任意のnitを区別し、並行して変更の全体とテストを読むことを求める。この運用に当てはめると、コメント区分の追加とレビュー範囲の縮小は独立した選択になる。 [レビュー基準](https://google.github.io/eng-practices/review/reviewer/standard.html) [大きい変更の読み方](https://google.github.io/eng-practices/review/reviewer/navigate.html)
- Gerritはレビューのラベルとsubmit requirementを別に持つ。GitHubのブランチ保護も承認と状態チェックを別要件として設定できる。停止理由を明示しても、CI証拠をPRの現HEADに結び付ける作業は必要になる。 [Gerritのsubmit requirements](https://gerrit-review.googlesource.com/Documentation/config-submit-requirements.html) [GitHubのブランチ保護](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)
- Microsoftでの実測研究は、欠陥以外にも知識共有や設計改善をレビューの成果として報告している。指摘を単位とする採用・有用性と、停止を単位とするゲートの適切さを分けて測る根拠になる。 [Bacchelli・Bird, ICSE 2013](https://www.microsoft.com/en-us/research/publication/expectations-outcomes-and-challenges-of-modern-code-review/) [Bosu・Greiler・Bird, MSR 2015](https://www.microsoft.com/en-us/research/publication/characteristics-of-useful-code-reviews-an-empirical-study-at-microsoft/)

## データと再現

リポジトリのルートで以下を実行すると、公開した分析入力と修正コミットから集計表が再現される。旧ラウンドの結果と指摘の対応、公開した分類データ、層化標本の全件判定を照合したスナップショットを使用する。

```bash
bash knowledge/runs/run-formal-review-severity-audit-20261203/repro.sh
```

- [reviews.jsonl](reviews.jsonl) は公開PR番号、比較元とレビュー時のHEAD、差分の追加・削除行とバイナリ数、モデルと取得可能な使用量、GitHubのマージ時刻との差、CIの観測数を含む。作業種別は `collect.py` のパス規則を適用した。実験・評価ラベルのある親または対象Issueも研究とした。旧CLIのcontextにはラベルが無いためパスで判定した。両方または複数PR間の種別が異なる束はmixed。
- [findings.csv](findings.csv) のキーはレビューとその中の1始まりの指摘順。`historical_code` は当初の符号、`screen_severity` は題名の規則による一次分類、`historical_response_text` と `parent_response_text` は明示した文言から読み取れる採否。`resolution_receipt` は旧CLIの公開済み解決記録の有無で、採用率から分けた。
- [adjudications.csv](adjudications.csv) は本文を再判定した標本、停止要否、理由、親対応を持つ。観測していない行の `unresolved` は関門の判定に使えない。
- [source.json](source.json) は対象外にした進行の内訳を含む。CI照会は `CI` workflow の `pull_request` をREST APIでページ取得し、PR番号を優先し番号が無い場合は同じリポジトリの一意なブランチで結んだ。workflow作成時刻、再実行の開始時刻とGitHubの `mergedAt` を使用した。マージなしのPRは取得時刻で打ち切り、マージ前に作成されなかったCIは除いた。実行に失敗またはキャンセルしたrunも起動として数え、mainのCI・別workflow・手元のpre-pushは含めていない。枝名の変更・APIに残らない過去runがあり得る。 [GitHub ActionsのWorkflow Runs API](https://docs.github.com/en/rest/actions/workflow-runs)

非公開保存元からの再抽出は `collect.py INPUT OUTPUT`。INPUTに以下を置く。出力は公開用の3ファイルに絞り、自由文、セッション識別子、ローカルパスを引き継がない。Gitヒストリの比較元と対象HEADがローカルに必要。

| INPUT内の名前 | 内容 |
| --- | --- |
| `cutoff.txt` | 取得時刻をタイムゾーン付きISO8601で1行 |
| `snapshot/` | 進行別のstateと各reviewラウンドのrequest、context、result、ランナーresult |
| `previous/` | 期間内の旧親レビュー別のresult、execution、解決receipt |
| `legacy/` | 10月のPR単位の旧レビューの `review.json` を1ファイルずつ |
| `prior-revs.json`、`prior-rows.json`、`prior-domain.json`、`prior-prs.json`、`codes.txt`、`titles.txt` | 当初報告の一時集計。元のファイル名のうちJSON4種に `prior-` を付けた |
| `prs.json` | PR番号をキーにGraphQLの `mergedAt`、`headRefOid` を保存 |
| `ci-first.jsonl`、`ci-second.jsonl` | Actions REST APIのトリガー `pull_request` を11月14〜24日と11月25日〜12月3日の2区間で取得。各行は `runs` と、runごとの `id, prs, head_branch, head_repo, created_at, run_attempt` を持つ |
| `ci-attempts.json` | 同じrunのattempt 2以降の `id, run_attempt, run_started_at` の配列 |
