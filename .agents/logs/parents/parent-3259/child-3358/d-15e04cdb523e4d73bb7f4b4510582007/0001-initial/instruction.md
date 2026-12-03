# 担当: push前の規約テストの資源要求を直し、ローカル検証を変更箇所の回帰に絞る

担当Issueの本文に従って実装する。根拠は下の付録（親 #3259 の調査担当 survey-gates の報告のA節と、survey-queue の報告の「CPU と実行先の採否」）。

## 決定済みの方針（親の判断）
- `scripts.ci_metrics.prepush` を独立サービスで動かすときの資源要求を CPU 1枠・約3 GiB にする。値は同一HEAD・同じノード集合でのピークメモリ実測で確かめて決め、根拠をPRに書く。
- 通常のローカル検証は変更箇所の回帰・再現を既定にし、全件CPU検証はGitHub CIに任せる。例外（ローカル固有の入力、CIで再現できない障害、合意済みの受入計測）を明記する。
- 規約テストのターン内実行は、資源要求の是正で待ちが解消することを前提に、条件（共有ラッパー経由、待ち時間の扱い）を明確にする。一律の同期化はしない。
- GitHubのブランチ保護・必須チェックの設定は変えない（人間の判断事項。今回は見送り）。CPU短時間専用枠・agingは実装しない。

## 進め方・判断の範囲
- 変更対象は local_jobs・local_pytest・prepush 周辺と `worker_prompt.md`・`parent-session/references/workers.md`。同じ文書を委任時の分岐規則の子（別担当）も変更するため、文言は自分の担当範囲の段落に絞る。
- 稼働中の他の親のlocal jobに影響する設定値の変更は、既存jobの読み取りと互換を保つ。
- 成果: ready PR（日本語、`Closes #<担当Issue>`、`Refs #3259`）、受入条件ごとの証拠（ピークメモリ実測を含む）。最終報告にPR番号・完全なHEAD・検証結果。

## 付録1: survey-gates の報告（2026-12-03、基準 47593f9）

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


## 付録2: survey-queue の報告（CPUの節を参照）

#3259 E は、**既存の共有 FIFO に実行時間の見積もりを付けて予約する方式**を推奨します。実行内容と予算が合意済みなら、先行ジョブがあってもその場で登録します。順番と GPU の排他は既存のキューが守り、他の親は `list` と `status` で開始・終了の見込みを確認できます。

調査基準は `origin/main` と一致する `47593f914101d0d3266cf0983eb0c24bb27f79a8`、作業 branch は `codex/parent-3259-issue-3259-survey-queue` です。このターンはコードと履歴の読み取り調査で、以下の実装・E2E・導入効果は未検証です。

### 空き確認の往復が発生した理由

FIFO はすでに、公開済みの先頭ジョブを、必要な枠が取れ次第開始します。`half` は最大2件、`all` は排他で、待機中の先頭を後続は追い越しません。現行 `add` はコマンドと `--name`、`--provider`、`--session`、`--issue`、`--resource`、`--idempotency-key`、実行フラグを受け取ります。`status` は稼働・件数、`list` は実行順・枠・PID・状態・待機理由を表示します。予定時刻の欄はありません。CUDA Actions は同じ GPU ロックを共有しますが、Actions の学習キューは別ディレクトリで、手動 CUDA テストは共通ロックを5秒で取れなければ失敗します。FIFO の順番は各キュー内の契約です。 [training_queue.sh:567](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/training-queue/scripts/training_queue.sh#L567) [training_queue.sh:1420](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/training-queue/scripts/training_queue.sh#L1420) [training_queue.sh:1516](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/training-queue/scripts/training_queue.sh#L1516) [enqueue_training.sh:94](https://github.com/Motoki0705/tennis-lab/blob/47593f9/scripts/github_actions/enqueue_training.sh#L94) [local-gpu-tests.yml:70](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.github/workflows/local-gpu-tests.yml#L70)

#2702 では、**本番ジョブは空きを確認してから投入する**と当時の要件合意に明記されていました。親の `primary_turn2.md` は投入直前に他ジョブがあれば `needs_parent` と指示し、第3〜7ターンでも同条件を継続しました。#2707 の専有中に #2702 は投入0件で **03:22:47 JST** に戻り、先行ジョブは **03:39:53** に終了、#2702 の最初の登録は **03:41:31** でした。約19分のうち約17分は先行ジョブの残り時間です。予約で省けるのは空き確認と再指示の往復で、先行ジョブの実行時間は待ちとして残ります。親は掲示板用の `info_gpu_plan1.md:1` で「5〜6時間の見込み」と「後ろに並べてよい」を共有していました。先行ジョブを押しのけない順序は既存 FIFO が担い、予定の共有は人手に頼っていたと判断します。 [#2702 の要件合意](https://github.com/Motoki0705/tennis-lab/issues/3178#issuecomment-7317769383) [初回の投入指示](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/logs/parents/parent-2702/child-2702/d-71c56bd6917a44c7a1001efede2b151e/0005-resume/instruction.md#L14) [投入0件の報告](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/logs/parents/parent-2702/child-2702/d-71c56bd6917a44c7a1001efede2b151e/0006-resume/final.md#L3)

直近7日間に公開された委任710ターンを語句検索し、#2707 でも本番速度計測に同じ空き条件を確認しました。同じ親は短い smoke・build には末尾への登録を許可し、後の速度再計測では実行時に外部 CPU 負荷を測る条件を明記していました。この2親で運用を確認できましたが、全体への普及度は未確認です。速度計測に必要な実行時の負荷確認は、予約後も計測側で扱います。 [#2707 本番の指示](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/logs/parents/parent-2707/child-2707/d-04f70793e4ec4bd3b8ecf3f18bd23688/0002-resume/instruction.md#L37) [短いジョブの指示](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/logs/parents/parent-2707/child-2707/d-04f70793e4ec4bd3b8ecf3f18bd23688/0011-resume/instruction.md#L25) [速度再計測の条件](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/logs/parents/parent-2707/child-2707/d-04f70793e4ec4bd3b8ecf3f18bd23688/0017-resume/instruction.md#L26)

### 履歴から再集計した待ち時間

| 対象 | 待ちを計測できた件数 | 中央値 | P90 | 最大 |
|---|---:|---:|---:|---:|
| 共有 GPU キュー、11/26 12:35〜12/03 12:35 JST | 244 / 終端308件 | 18分49秒 | 3時間57分 | 6時間37分 |
| CPU local job、#3060 merge〜12/03 12:35 JST | 468 / 登録495件 | 0秒 | 14分46秒 | 9時間57分 |
| うち pre-push コマンド | 183 / 登録189件 | 0秒 | 14分47秒 | 2時間36分 |

GPU は `.training_queue/control/completions/` をジョブ ID で `.training_queue/repro/*[local path]` と結合し、登録から `captured_at` までを開始待ちの近似としました。残り64件は取消で開始記録がありません。Actions 側の別キューの実績と、過去の各待ちの原因内訳は未確認です。#2702 の掲示板見積もりと照合できる PT16 全件精度は、Swin-L が約90分の見込みに対して約77分、ViT-L が約180分に対して約140分でした。見積もりの精度はこの2件では一般化できません。 [training_queue.sh:735](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/training-queue/scripts/training_queue.sh#L735) [PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197)

CPU は `[local path]` の `resources.wait_seconds` と `output.log` を集計しました。正の待ち177件のうち、CPU とメモリの両方が待機理由に出たものが123件、CPU のみ37件、メモリのみ17件でした。枠取得前の取消24件は待ち分布から外しています。#2702 の `codino-knowledge-node-prepush` は **4,879.7秒待ち・取得後78.6秒**、#3101 の `pr3219-prepush` は **4,849.7秒待ち・取得後82.2秒**でした。`i3228-cpu-scale` は8 CPU枠・18 GiBを要求し、**9時間57分待つ間に後発105件が先に枠を取得**しました。後発が先に起動できる現行方式で長い待ちを観測した事例です。105件すべてが遅延の原因だったかは未確認です。 [PR #3219](https://github.com/Motoki0705/tennis-lab/pull/3219) [local_jobs.py:630](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/ops/parent/local_jobs.py#L630)

#3049／PR #3060 は、同一 Linux UID の前景 pytest と detached job が共有する CPU・メモリ枠を導入済みです。12 vCPU の既定は10枠で、メモリは物理 RAM の2/3です。CPU とメモリの両方が収まるジョブを入れ、プロセスグループか cgroup が空になるまで枠を保持します。投入順を記録する待ち行列はありません。PR の回帰検証は確認できました。同条件でのピーク PSI・swap・監視生存の比較結果は未確認です。 [local_resources.py:79](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/ops/lib/local_resources.py#L79) [local_resources.py:198](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/ops/lib/local_resources.py#L198) [PR #3060](https://github.com/Motoki0705/tennis-lab/pull/3060)

### GPU 予約の設計

- **登録・更新・実績。** `add --estimate-seconds N` で正整数の実行見積もりをジョブのヘッダーに保存します。単位は秒で、キュー待ちを含めません。ジョブ ID を指定する `set-estimate` で待機中・実行中の見積もりを更新できるようにし、実行開始からの総秒数を指定します。初回値、更新値・更新時刻、実行開始、検証済みの終端時刻を記録します。終了時の小さな completion record に初回値と開始時点の値を残し、実績との差を履歴の整理後も計算できるようにします。取消・起動前失敗・短期失敗は成功実行の誤差と分けます。
- **予定の表示。** `list --schedule` と `status --schedule` に、Issue・枠・順番・経過待ち・見積もり・開始／終了予定・算出時刻を出します。各枠の残り時間を起点に FIFO 順で計算し、`half` は1枠、`all` は2枠の解放を待ちます。旧ジョブの所要不明や見積もり超過が後続の予定を左右する場合、その予定は `unknown` と理由を表示します。停止中の worker、D: 容量待ち、終了処理、説明できない共有ロック待ちも同様です。表示範囲はローカルキューで、別キューや raw CUDA CI の今後の利用は予測できません。
- **順序と互換性。** 予約は同じ FIFO の末尾に置きます。初回見積もり付きの登録だけ request hash を拡張し、見積もりなしの旧リクエストは現行ハッシュで再送できます。更新はジョブ ID に付く原子的な記録とし、実行内容・初回登録の同一性・順番を変えません。同じキーでの再送は元の `queued: <job>.job` を返し、親の `wait.kind: "queue"` と終端照合につなぎます。旧ジョブはファイル名・履歴を維持し、欠けた時刻は不明扱いとします。稼働中の bash を上書きせず、ジョブが終わってから worker と配布 bundle を切り替えます。 [training_queue.sh:625](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/training-queue/scripts/training_queue.sh#L625) [queue_history.py:163](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/training-queue/scripts/queue_history.py#L163) [worker_wait_sources.py:185](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/ops/parent/worker_wait_sources.py#L185)
- **運用。** 親は委任前に共有 worker の稼働を確認します。子は合意済みのジョブを安定したキーと見積もりで登録し、返った `.job` ID を待機宣言します。混雑だけを理由に親へ返す条件は委任テンプレートから外します。計測同士の依存や parity は従来どおり前段の結果で判断します。 [workers.md:99](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/parent-session/references/workers.md#L99)

固定時刻の予約や予約優先枠は、別キューと CUDA CI も同一計画に参加させる必要があるため見送ります。GPU backfill も初回は見送ります。先頭の `all` が片枠の解放を待つ間に短い `half` を入れる余地はありますが、見積もり超過で先頭を遅らせます。再検討の条件は、空き枠の実測と、先行予約を遅らせずに収められる実行上限の根拠が揃うことです。 [Slurm の固定時刻予約](https://slurm.schedmd.com/reservations.html) [Slurm の backfill と時間上限](https://slurm.schedmd.com/sched_config.html#backfill)

### CPU と実行先の採否

- **要求量の適正化を部分採用。** 単独の `scripts.ci_metrics.prepush` は既に `pytest -n 0` を指定します。detached では汎用コマンドとして既定4枠・9 GiBを取るため、この入口は既存の指定で **1枠・3 GiB** を初期値にできます。履歴上も、1枠・3 GiBの80件は待ち P90 が7分11秒、4枠・9 GiBで枠を取れた51件は50分06秒でした。実行時刻と対象が異なる観測値です。同じ HEAD・ノード集合の待ち＋実行時間とピークメモリを比較して採用し、A の pre-push 方針と合わせます。 [prepush.py:235](https://github.com/Motoki0705/tennis-lab/blob/47593f9/scripts/ci_metrics/prepush.py#L235) [local_pytest.py:106](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/ops/lib/local_pytest.py#L106) [local_jobs.py:544](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/ops/parent/local_jobs.py#L544)
- **短時間専用枠は見送り、aging は別 Issue 候補。** 固定枠は空いていても通常ジョブの使える枠を減らします。先に要求量を適正化し、それでも長い追い越し待ちが再現するなら、一定時間を超えた最古の待機ジョブが入れるまで、そのジョブと競合する後続の新規取得を止める方式を比較します。CPU・メモリの両方を対象にし、既存 lease の解放と待機者の取消・消失を検証します。
- **実行先の選択を部分採用。** 共有資産やホスト固有条件を要しない全件 CPU 回帰は、A と合わせて既存の GitHub-hosted CI の10分割を使います。ローカル資産、実機 CUDA、同機種の速度比較は対応する既存入口で検証します。#3101 の18〜24分は事例値です。実行先の自動切替は、資産の同一性、環境、認可と費用を判定する追加機構が必要なため見送ります。 [#3259 の #3101 観測記録](https://github.com/Motoki0705/tennis-lab/issues/3259) [ci.yml:168](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.github/workflows/ci.yml#L168) [GitHub-hosted runner の仕様](https://docs.github.com/en/actions/how-tos/write-workflows/choose-where-workflows-run/choose-the-runner-for-a-job)

### 実装順・受入・判断事項

1. **予約登録と履歴を実装。** 対象は `training_queue.sh`、`queue_history.py`、`src/utils/training_queue.py`。同時登録、同一キーの再送、登録直後の中断、見積もり更新と終端の競合、旧ジョブ・整理済み履歴を検証します。
2. **見込み表示と運用を接続。** `training-queue/SKILL.md` と `parent-session/references/workers.md` を更新し、`install_queue_bundle.sh` の配布境界を検証します。固定時刻の単体テストと、一時ディレクトリ・実 `flock`・CPUだけのダミーコマンドによる E2E を使います。受入は、先行 `half` が動く間に専有ジョブを登録でき、後続 `half` がそれを追い越さず、CUDA CI 相当のロック・D: 拒否・取消時にも二重起動や早期解放が起きないことです。既存の `test_all_is_exclusive_and_preserves_local_fifo`、`test_idempotent_add_concurrent_callers_execute_once`、`test_installed_queue_runs_outside_repository_with_system_python_only` を再利用できます。実装と回帰・E2E の工数は **2〜3作業日程度の見積もり**です。 [queue E2E](https://github.com/Motoki0705/tennis-lab/blob/47593f9/tests/e2e/skills/test_training_queue.py#L970) [配布版の検証](https://github.com/Motoki0705/tennis-lab/blob/47593f9/tests/integration/github/test_local_gpu_actions.py#L261)
3. **導入後に Heavy 研究1件で比較。** 空き確認目的の差し戻し、実際の資源待ち、登録時の開始見込みと実績の差、実行時間の見積もり誤差を記録します。#2702 を比較元にし、ジョブ構成・混雑・先行ジョブの違いを明記します。CPU 側は要求量変更の前後で短いジョブの P90 と長いジョブの待ちを確認します。

人間に確定してもらいたい選択は3点です。

- **予約の優先度。** 同一 FIFO を推奨します。指定時刻の優先確保が必要なら、共有ロック全体の運用を別に合意します。
- **最大待ち。** 初回は自動失効なしで、経過待ちを表示する案を推奨します。開始期限を越えたら取り消す要件がある場合は、必要なジョブだけが指定できる期限を別途設計します。
- **見積もりの必須範囲。** 委任する本番学習・全件計測は Skill で必須とし、短い smoke、既存の自動呼出し、人の手動投入は任意とする案を推奨します。全 caller に必須とする案は、算出元と移行が揃った時点で比較できます。

