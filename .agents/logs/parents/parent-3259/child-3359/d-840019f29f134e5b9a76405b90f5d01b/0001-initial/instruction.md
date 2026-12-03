# 担当: 委任時に許可した分岐・停止条件でワーカーを進める手順を定める

担当Issueの本文に従って、Skillと共通ワーカー指示を変更する。根拠は下の付録（親 #3259 の調査担当 survey-gates の報告のB節）。

## 決定済みの方針（親の判断）
- CLI・schemaは変えず、既存の待機宣言と判断記録で運用できる文言にする。
- 関門不合格時は後段を実行しないことを既定にする。例外は、合意内なら親が判断し、変わり得る判断・追加費用・承認範囲を判断記録に残す。目的・受入・予算が変わる場合は人間と合意し直す。
- 原因調査の前に「どの観測なら採否・受入・研究結論が変わるか」を確認し、変わらなければ一次証拠と欠測理由を記録して終える。
- 同じ固定入力・資源で連続する段階は1ジョブにまとめてよい。段階ごとの結果・終了値・固定HEAD・hash/receiptを保存し、資源や判断が変わる境界では既存の待機を使う。

## 進め方・判断の範囲
- 対象は `.agents/skills/parent-session/references/workers.md`・`finish.md`、`.agents/ops/parent/worker_prompt.md`。同じ文書をローカル検証の範囲を扱う子（別担当）も変更するため、文言は自分の担当範囲の段落に絞る。ドキュメントを二重管理しない（AGENTS.md）。規約テスト（agents-documentation）を通す。
- 成果: ready PR（日本語、`Closes #<担当Issue>`、`Refs #3259`）。最終報告にPR番号・完全なHEAD・検証結果。

## 付録: survey-gates の報告（2026-12-03、基準 47593f9）

#3259 の **A は部分採用、B は採用**を推奨します。A はローカル全件 pytest の常用をやめ、変更箇所の回帰・再現と push 前の規約テストを残します。81分待った規約テストは、直列実行に合わせて既存の資源要求を直すのが先です。B は委任時に再試行・停止・追加調査の条件を明記し、同じ入力と資源で連続する段階を一つのジョブにまとめます。

調査対象は取得時の `origin/main` `47593f914101d0d3266cf0983eb0c24bb27f79a8` です。指定ブランチ `codex/parent-3259-issue-3259-survey-gates` は clean で、追加コミット・PR はありません。検証は既存の実行記録、CI 成果物、現行の規約テスト選択プレビューで行いました。

## A　テスト実行と検証関門

| 関門 | 現行の条件と重複 | 実測と検出実績 |
|---|---|---|
| pre-commit | commit 時に対象 Python ファイルの Ruff・mypy。CI の Lint と一部重複する。CI は Rust と計測ツールも検査する。 | #2702 の最終修正ではフック対象なし。#3101 は通過を確認。フック単独の所要と検出件数は未確認。失敗時は修正して再 commit する。 [フック設定:1](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.pre-commit-config.yaml#L1) · [CI:131](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.github/workflows/ci.yml#L131) |
| push 前の規約テスト | 通常PR・major修正の各 push 前。コミット済み差分から選択し、`-n 0` で実行する。共通指示の「目安1分以上」と `waiting: local` が、約1分の検証でもターンを切る運用につながっている。 | #2702 primary では成功9件、起動引数エラー1件、規約違反の検出0件。CI に繰り延べられる検査がある。失敗時は該当範囲を再実行する。 [worker_prompt.md:34](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/ops/parent/worker_prompt.md#L34) · [prepush.py:107](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/scripts/ci_metrics/prepush.py#L107) |
| CPU 資源調停・ローカル検証 | #3049/#3060 で前景 pytest と独立サービスに共有 CPU・メモリ枠を導入済み。12 vCPU のホストでは CPU 10枠。汎用コマンドの既定要求は最大4枠・9,216 MiB。 | #2702 は実行78.6秒に対し待ち4,879.7秒、#3219 は82.2秒に対し4,849.7秒。双方とも外側のサービスが4枠を要求した。#3219 の広域 CPU 検証は再実行1回あたり最大約3時間半だった。 [#3060](https://github.com/Motoki0705/tennis-lab/pull/3060) · [local_jobs.py:544](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/ops/parent/local_jobs.py#L544) |
| 正式レビュー | ready PR に親が依頼し、PR CI と並行。major の修正は親が指摘と回帰結果を照合し、同じ進行を再開する。 | 保存済みの #3197 の正式レビューは1回、7分44秒。公開図表を再生成できない commit 指定を1件検出し、修正ターンは24分37秒。#3101 の最初の3 PR は各6分26秒〜8分31秒で計17件。元報告にある #3197 の第2回は正式レビュー記録から確認できなかった。 [#3197の指摘](https://github.com/Motoki0705/tennis-lab/pull/3197#issuecomment-7337433718) · [review.md:44](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/skills/parent-session/references/review.md#L44) |
| GitHub CI | 通常PR は Lint、CPU 10 shard、system-deps、PostgreSQL を `Python` に集約。通常の差分では一部の suite を繰り延べ、共有基盤の変更・rename/delete・差分不明などでは全件を要求する。 | #3101 の最初の3 PR は CI 10 run 中、成功4・失敗6、作成から完了まで18分19秒〜24分09秒。例として #3205 で `owner_mode` 必須化に伴う fixture エラー、#3219 で引継ぎ時の `expiry_id` 欠落を検出した。#3197 は成功5・取消2・失敗1。失敗は判断記録の E2E で、PR差分との因果は未確認。 [#3205の失敗](https://github.com/Motoki0705/tennis-lab/actions/runs/46726598008) · [#3219の失敗](https://github.com/Motoki0705/tennis-lab/actions/runs/46771587232) · [#3197の失敗](https://github.com/Motoki0705/tennis-lab/actions/runs/46713258800) |
| マージ関門 | 自動進行はレビュー処理、担当・停止状態・依存・PR形状を照合し、現HEADの `Python` が `completed/success` のときに進む。取得後にHEADを再照合し、送信に `--match-head-commit` を使う。記録専用PRは `Knowledge library` の成果物を PR・HEAD・base・test merge・run・attempt と照合する。 | 上記4 PR の最終 `Python` 成功から merge までは17〜39秒。通常経路の `Python` 成功は、その run が要求した範囲の成功を示す。 [merge_gate_policy.py:14](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/ops/review/merge_gate_policy.py#L14) · [progression.py:758](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/ops/review/progression.py#L758) · [knowledge_ci.py:190](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/ops/lib/knowledge_ci.py#L190) |

### 再集計で確認した差

- **#2702** の primary で `prepush` 名義の local job は**10件**。8件の成功を `waiting: local` で受け渡し、そのうち4件が自動再開10回を消費しました。別の成功1件 `codino-prepush-verified` は初回の GPU smoke 待ちと並行し、残り1件は起動引数エラーでした。全10件の枠待ちは5,209.1秒、枠取得後は724.7秒。単独で最長だったのは `20261202T051031Z_b5e842c9ea1c_codino-knowledge-node-prepush` です。元報告の9件は、並行した成功1件を除いた件数と一致します。証拠は `[local path]` と [公開ワーカーログ](https://github.com/Motoki0705/tennis-lab/tree/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/logs/parents/parent-2702/child-2702/d-71c56bd6917a44c7a1001efede2b151e)。
- **#3101** の #3219 は、major 修正後のローカル CPU 全件で **27,948成功・2失敗・109スキップ、3時間27分**。修正後の再実行は **27,950成功・109スキップ、1時間50分**。自己検査時の残り CPU 群では76件が失敗し、隔離 checkout でその76件は全件成功しました。12月2日 01:30〜21:30 JST に切って #3219 の広域検証・絞り直し・規約テストの実行区間を重複除去すると、**10時間27分（枠取得後7時間51分、実行と重ならない枠待ち2時間36分）**。元報告の約10.8時間と集計対象に差があります。証拠は `parent-sessions/local-jobs/*pr3219-{selfcheck,major,prepush}*` と [自己検査の報告](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/logs/parents/parent-3101/child-3202/d-fee873adfa6d428da38728349eab8699/0010-resume/final.md#L18)。
- **CI の重複は PR ごとに異なります。** #3205 の同一HEADでは、ローカル120件のうち文書116件が CI と重複し、architecture の4件は CI が繰り延べました。#3212 でも architecture suite は繰り延べ。#3219 の最終HEADはローカル規約テストの両 suite を含む全28,321件を CI が選択し、20分35秒で完了しました。#3197 の最終CIも全28,277件を選択しました。CI はテスト用マージ上の実行なので、ローカルとの件数・環境差を含む比較です。 [#3205のCI](https://github.com/Motoki0705/tennis-lab/actions/runs/46737901276) · [#3212のCI](https://github.com/Motoki0705/tennis-lab/actions/runs/46761897877) · [#3219のCI](https://github.com/Motoki0705/tennis-lab/actions/runs/46888643174) · [#3197のCI](https://github.com/Motoki0705/tennis-lab/actions/runs/46879205326)

### 採否と実施順

1. **採用。ローカルは変更箇所の回帰・再現を既定にし、通常の全件 CPU 検証は GitHub CI へ寄せる。** `workers.md` の全体 pytest の例と、`worker_prompt.md` の通常検証の指示を直せば開始できます。ローカル固有の入力、CIで再現できない障害、合意済みの受入計測には必要な範囲を実行します。#3101 後段の #3285 では、対象88件・修正後208件をローカルで確認し、2つのHEADのCIが約20分・21分で成功した実例があります。 [#3285](https://github.com/Motoki0705/tennis-lab/pull/3285)
2. **採用。規約テストの資源要求を直し、条件付きでターン内実行する。** まず既存設定で、独立サービスを使う `prepush` に CPU 1枠・3,072 MiB を明示します。81分待った両事例は、最初の待機記録に残る予約量に対してこの要求なら収まります。短時間のターン内実行でも共有ラッパーを経由します。現行の前景ラッパーは枠を待ち続けるので、待ち時間の上限と安全な引き渡しが必要なら、受付側の小変更を追加します。一律の同期化はワーカー枠を長時間保持するリスクがあります。専用優先枠は要求量是正後も待ちが残る場合に E で比較します。 [local_pytest.py:211](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/ops/lib/local_pytest.py#L211)
3. **部分採用。変更パスによる選択は #3051/#3070 を再利用し、規約テストの CI 移管は対象ごとに行う。** #2891 の調査では92 CI attempt中19件が規約テストだけで失敗し、#3070 は既知の失敗6ノードを選べています。全面省略の根拠は不足しています。移管するノードは、繰り延べられる architecture も含めて現HEADの `Python` 成功の条件に入れます。別 workflow へ移す場合も通常PRの必須集約まで接続します。#2609 のレーン設計と調整し、別の選択器は追加しません。 [#2891の再調査](https://github.com/Motoki0705/tennis-lab/issues/2891#issuecomment-7297085196) · [#3070](https://github.com/Motoki0705/tennis-lab/pull/3070) · [#2609](https://github.com/Motoki0705/tennis-lab/issues/2609)

受入では、既知の選択漏れ、同時に CPU を7枠使用中の1枠ジョブ、全枠使用時の待機、規約テスト失敗、旧HEAD・欠落・skip のCI結果を再現し、検証漏れでマージしないことを確認します。既存の `test_prepush.py`、`test_pytest_lock.py:305`、`test_ci_artifacts.py:151`、`test_merge_gate_policy.py` を使えます。実運用では同種PRの枠待ち、再開回数、push後の再検証、規約違反の検出を比較します。

**人間に決めてほしい範囲**は、手動マージにも必須チェックを強制するかです。GitHub API で `main` のブランチ保護と適用ルールが空であることを確認しました。先に自動進行内で試行し、全経路への強制が必要なら別 Issue で必須集約を設計する案を推奨します。記録専用・ログ専用の既存経路があるため、単純に `Python` を GitHub の必須チェックへ設定すると対象外PRが止まり得ます。 [GitHub の必須チェック仕様](https://docs.github.com/en/pull-requests/how-tos/merge-and-close-pull-requests/troubleshooting-required-status-checks)

## B　事前に許可した分岐でワーカーを進める

| 観測 | 再集計 |
|---|---|
| #2702 TRT16、親の第4〜7ターン | 公開ログの `0012–0017` に相当。手動起動4回（最初の指示と追加3回）、自動再開2回。08:15〜09:33 の78分25秒のうち、ワーカー稼働59分20秒、ターン間19分05秒。2 GiB ジョブを投入したターンまで広げると98分10秒。6 run の入力 **34.841M**、うち cache read **34.350M**、cache write **0**、出力 **137,348**。親の08〜09時台は、別担当の操作も含め、通常入力212、cache read 15.736M、cache creation 0.192M、出力72,882。 |
| #2702 GPU と結果 | `repro/*[local path]` の捕捉時刻から出力ログ最終更新までで、build・parity・診断13件は **36分20秒**、全件診断は **3時間53分40秒**。systemd journal の枠占有はそれぞれ36分21秒と3時間59分41秒。4 GiB で build は成功しましたが、parity は不合格。全件でも score ≥0.50 の IoU P05 は約0.94で、基準0.98を下回り、採用判断は変わりませんでした。 [#3197の結果](https://github.com/Motoki0705/tennis-lab/pull/3197) |
| #3101 の最初の3段階 | 23 run 中、親の手動起動8、CI修正2、ローカル結果からの自動再開13。ワーカー入力 **206.339M**、うち cache read **201.785M**、cache write **0**、出力 **625,605**。21:30 JST の区切りでは、初回調査込みで22 run、ワーカー稼働約4時間47分。初回調査は02:01:41に終了しましたが、親がその run 自身を `--after-run` に渡したため03:41頃まで後続を待ちました。 [worker_wait.py:94](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/ops/parent/worker_wait.py#L94) |
| Heavy 比較 #2742 / #2859 | 子の7 run で入力56.526M、うち cache read 55.148M、cache write 0、出力256,114。21時間近い空白は `needs_parent` の終端を親が知るまでの区間でした。この事例には、分岐の事前許可に加えて #3043 系の終端通知が必要です。 [#2742](https://github.com/Motoki0705/tennis-lab/issues/2742) · [#2891の追跡](https://github.com/Motoki0705/tennis-lab/issues/2891#issuecomment-7297085196) |

ワーカーの token は `parent-sessions/worker-runs/*[local path]` の累積 `turn.completed.usage` の差分です。親の token は同 registry が指す Claude transcript を message ID で重複除去しました。時間は run の開始・終了記録、GPU は保存済みログと journal を使用しました。ターン間には資源待ちと親の判断時間の両方が含まれます。

**親に戻す条件**は、`--planning` の採否、合意・受入・権限・費用上限の変更、明示的な停止や予算超過、結果が決め手になる想定外、正式レビュー後の指摘処理と受入です。既に許可された有限回の再試行、成功条件を満たした後段、通常PRのCI待ち、合意内の可逆な選択は既存手順で進められます。#2702 の第5ターンにも parity 不合格なら停止という条件があり、第7ターンで親が診断を追加しました。ここには、例外がどの判断を変え得るかを記録する規則が効きます。 [workers.md:42](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/skills/parent-session/references/workers.md#L42) · [finish.md:11](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/skills/parent-session/references/finish.md#L11) · [第7ターンの指示](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/logs/parents/parent-2702/child-2702/d-71c56bd6917a44c7a1001efede2b151e/0017-resume/instruction.md#L16)

- **事前分岐を採用。** `workers.md` の委任時の項目に、判定に使う証拠、許される条件変更、上限、停止条件、返す証拠を書く。`worker_prompt.md` から参照し、CLI/schema は既存のまま試せます。原因調査の前に「どの観測なら採否・受入・研究結論が変わるか」を確認し、変わる判断がなければ一次証拠と欠測理由を記録して閉じます。
- **単一ジョブは部分採用。** 同じ固定入力と資源で順に走る smoke・build・parity をまとめます。たとえば 2 GiB の build が明示的な workspace 不足で、変換可否が必要な判断を変え得る場合に限り、4 GiB を1回許可します。build 成功時だけ parity、parity 成功時だけ全件へ進みます。まとめると再開と中間の枠待ちが減る一方、保持時間が延び、失敗時に前段をやり直す可能性があります。段階ごとの結果、終了値、固定HEAD、hash・receipt を保存し、資源や判断が変わる境界では既存の待機を使います。 [条件別の有限再試行と失敗経路の先行例](https://docs.aws.amazon.com/step-functions/latest/dg/concepts-error-handling.html)
- **逐次承認は判断境界に限定。** 関門不合格後の例外計測には、変わり得る判断、追加費用、承認範囲を `finish.md` の既存の判断記録へ残します。人間の選択肢は、合意内の例外を親が判断する運用と、追加の研究目的・予算をその都度合意する運用です。前者を既定とし、目的・受入・予算が変わる場合に後者を使う案を推奨します。

B の受入は、まず偽の build・parity 結果で、許可された1回だけの再試行、上限超過・未知の失敗での停止、parity 不合格時の後段未起動、再開時の証拠照合を確認します。その後、Heavy 研究1件と実装PR1件で、手動起動・自動再開・枠待ち・token・欠陥検出を比較します。今回の #2702 から見積もれるのは、停止条件を適用していれば後段の**約4時間の GPU 枠占有を避けられた**という反実仮想までです。方式導入後の効果は未測定です。

