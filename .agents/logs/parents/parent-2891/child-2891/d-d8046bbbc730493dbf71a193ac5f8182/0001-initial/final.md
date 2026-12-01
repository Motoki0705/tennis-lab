## 1. 結論

2026年11月29日17:00〜12月1日09:27 JSTの再集計では、CI・マージ経路で時間を使っている箇所は次の3つでした。

1. **失敗・majorから次のCI投入までの時間。** マージ済み実装PR 27件で、CI・正式レビューと重ならない修正・再投入区間は中央値29分、p90 **6時間32分**でした。この区間には着手待ちや別作業も含まれます。
2. **PR CIの反復。** 実装PR 31件で平均 **2.97 attempt/PR**、92 attempt中34件が失敗しました。成功attemptは中央値19分、readyからmergeまでにPR CIが動いていた時間は中央値55分でした。
3. **mainの失敗が別PRへ波及すること。** #2874の再公開違反はmainで3時間15分残り、#2951と#2997のPR CIを計4 attempt、合計 **81分47秒**失敗させました。#2993のmain CIで該当テストの成功まで確認しました。 [#2874のmain CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46377728472)・[#2993のmain CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46407191150)

## 2. 改善前との比較

| ID | 状態 | 改善前 | 現在 | 観測期間・データ源 |
|---|---|---|---|---|
| B1 マージ後の親停止 | 解消 | `main_ci_cancelled_before_start` が72時間で10件。マージ後確認は中央値22分 | **0件**。#2895以降の単一PR確認24件は中央値7.2秒 | 全観測窓。progression・判断記録とGitHubのmerge時刻 |
| B1 main CIの取消・失敗波及 | 残存 | CI 39 attempt中、開始前取消29件、成功8件 | CI 60 attempt中、開始前取消7件、失敗8件。CPUテスト付きの次の成功まで5区間、計8時間37分 | 改善前は11/29 13:30〜17:00。現在は全観測窓。Actions attempt・job・first-parent |
| B6 PR CIの修正往復 | 悪化 | 36 PRで99 run、平均2.75。失敗20件、新push取消14件、rerun 5件 | 31 PRで84 run・92 attempt。平均2.71 run、2.97 attempt。失敗34件、取消10件、rerun 8件 | 全観測窓。ActionsとPRの差分 |
| B6 正式レビュー後の修正 | 残存 | 27回、major 81%、レビュー中央値342秒。majorの開始→mergeは64分 | 26回、major 25件・approve 1件、中央値372秒。majorの開始→mergeは中央値66分、p90 8時間27分 | 全観測窓。progression内のreview runtime・GitHub |
| B7 hosted runner | 残存、待ち時間は縮小 | 最大41ジョブ、CPU待ち最大1,290秒 | 最大40ジョブ。CPU待ちは中央値2秒、p95 3秒、最大296秒。11/30正午以降は最大8秒 | 全観測窓と同時刻帯の比較。Actions jobの作成・開始・終了時刻 |

改善前の値は[#2891本文](https://github.com/Motoki0705/tennis-lab/issues/2891)に基づきます。PR CIとレビューは観測窓・PR構成が異なるため、表はそれぞれの窓での観測値です。

## 3. 詳細

### B1 — mainの実行結果とPRへの波及

mainへ入ったPRは**128件**で、first-parent上の2親merge commitが120件、共有memoryの単一親マージが8件でした。

| main push | attempt | 成功 | 失敗 | 取消 | うち開始前 | 終了時点で進行中 | rerun |
|---|---:|---:|---:|---:|---:|---:|---:|
| CI | 60 | 44 | 8 | 7 | 7 | 1 | 4 |
| Knowledge library | 30 | 26 | 1 | 3 | 0 | 0 | 0 |

CIのrerun 4件中3件は#2895のマージ前です。マージ後もCI 52 attempt中6件が開始前に取り消されました。11/30 09:17〜09:21には#2941、#2921のmain CIが順に取り消され、#2940が実行されました。CIはmainを同じconcurrency groupに置き、実行中の取消を無効にしています。Knowledge libraryは実行中も取り消します。設定箇所は `.github/workflows/ci.yml:45` と `.github/workflows/knowledge.yml:27` です。 [#2941のrun](https://github.com/Motoki0705/tennis-lab/actions/runs/46328021477)・[#2921のrun](https://github.com/Motoki0705/tennis-lab/actions/runs/46328217167)

現行gateは現PR HEADの `Python` 成功を待ち、merge commitと対象Issueの終了を確認して完了します。旧版で起動済みだった#2888はマージ後もmain CIを待ち、確認まで21分38秒かかりました。残る単一PR確認23件は最大8.4秒でした。コードは `.agents/ops/review/progression.py:705`、`:893`、`:922` です。 [#2895](https://github.com/Motoki0705/tennis-lab/pull/2895)・[#2888のmain CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46248775678)

| 最初の失敗SHA → 次の成功SHA（JST） | 間隔 | 失敗と回復の証拠 |
|---|---:|---|
| 11/29 17:02 #2890 `e0c982f` → 17:46 #2879 `b390649` | 44分32秒 | Knowledge libraryで既存記録の `sequence` 不変条件に違反。#2879は別の差分で成功し、履歴上の違反の是正は未確認。 [失敗run](https://github.com/Motoki0705/tennis-lab/actions/runs/46240700235) |
| 11/30 11:29 #2958 `526e668` → 12:23 #2955 `d7a4006` | 54分02秒 | `test_progression_cli.py::test_machine_notifications_do_not_claim_parent_verification` で判断記録の捕捉が `incomplete`。 [失敗run](https://github.com/Motoki0705/tennis-lab/actions/runs/46341200943) |
| 11/30 12:27 #2956 `d3055d2` → 14:40 #2970 `09eac3b` | 2時間12分30秒 | `test_training_queue.py::test_start_still_launches_detached_worker` で `status` が終了コード1。 [失敗run](https://github.com/Motoki0705/tennis-lab/actions/runs/46347213055) |
| 11/30 14:45 #2971 `6e26ed9` → 15:47 #2950 `f4fe92d` | 1時間01分50秒 | 判断記録の捕捉が同じテストで再び `incomplete`。#2977のPR CIにも同症状。 [main失敗](https://github.com/Motoki0705/tennis-lab/actions/runs/46361708127)・[PR失敗](https://github.com/Motoki0705/tennis-lab/actions/runs/46367331284) |
| 11/30 16:14 #2978 `41853f5` → 20:12 #2993 `45bca39` | 3時間57分58秒 | 最初はboard residentのテスト。#2874がテストをロック取得通知で同期させて修正。同じ#2874で入ったheading関数の再公開が#2986・#2969でも失敗し、#2993が修正。 [最初の失敗](https://github.com/Motoki0705/tennis-lab/actions/runs/46372243462)・[修正PR](https://github.com/Motoki0705/tennis-lab/pull/2993) |
| 12/1 06:17 #3031 `1024837` → 06:47 #3030 `a807f6c` | 30分15秒 | `explain_html/test_browser.py::test_browser_reader_editor_workflow` のブラウザログに `ERR_INTERNET_DISCONNECTED`。次の全CPU CIは成功。 [失敗run](https://github.com/Motoki0705/tennis-lab/actions/runs/46515158845) |

CI結果が実際に失敗と表示されてから次の全CPU成功までの合計は**7時間34分**でした。再公開違反は導入・修正PRを差分とテスト結果で確定しました。判断記録・training queue・browserは症状と次の成功まで確認しましたが、導入・修正PRの帰属は未確定です。

- **別PRの同一テスト失敗は6 attempt。** 失敗SHA以降をcheckout baseにしたPRを照合しました。内訳は再公開4件、判断記録1件、board resident 1件です。再公開の4件は#2951の `46378373289`、`46386456233`、`46396295105` と#2997の `46406025455` です。#2997では一時修正 `bcdc55474` と取り消し `ca56f6ccb` も確認しました。gateによる実起動はboard residentを修正した#2874の1件を確認しました。再公開4件に紐付くgate修正記録は0件でした。 [#2951の失敗例](https://github.com/Motoki0705/tennis-lab/actions/runs/46378373289)・[#2997の失敗](https://github.com/Motoki0705/tennis-lab/actions/runs/46406025455)
- **#2874のPR CIが通った理由はレーン選別です。** 成功runのplanは `architecture-boundaries` を繰り延べ、実行artifactにも該当nodeの結果がありませんでした。#2993のmain artifactには同nodeの成功が記録されています。設定とテストは `scripts/ci_metrics/lanes.json:116`、`tests/e2e/development/test_architecture_boundaries.py:2122` です。 [#2874のPR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46375373931)・[#2993のmain CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46407191150)

### B6 — PR CIとレビュー

- **CIの92 attempt**は成功47、失敗34、取消10、進行中1でした。【推】取消のうち9件は、同じPRの別HEADで次のrunが作られてから3分以内に終了しており、新pushによる取消と整合します。残る1件は原因未確認です。実装PRに付随するKnowledge libraryは9 PR・32 attempt、成功31・取消1でした。
- **失敗34件**は規約テストのみ19、規約と他テストの混在6、PRの変更領域と一致5、共有テスト3、帰属未確定1でした。規約失敗25件のうち13件は共有memoryの日付検証です。入力の検証日が11/30 JSTに進み、runnerの `date.today()` は11/29 UTCだったことを確認しました。この失敗を含むgate修正は5試行、実worker起動は4件でした。コードは `.agents/ops/shared_memory/validate.py:318` と `schema.py:257` です。 [#2940の失敗例](https://github.com/Motoki0705/tennis-lab/actions/runs/46283182169)
- **ready→mergeは27 PRで中央値1時間33分、p90 8時間40分。** CI進行中は中央値54分38秒・p90 1時間58分、CIと重ならない正式レビューは中央値0秒・p90 6分05秒、修正・再投入区間は中央値28分58秒・p90 6時間32分、その他は中央値75秒・p90 36分09秒でした。各値はPRごとの区間から算出した分位点です。readyイベントがなかった25件はPR作成時刻を使いました。
- **正式レビュー26回**の実行時間は中央値6分12秒、p90 7分47秒でした。観測内にマージしたmajor 24件はレビュー開始から中央値66分。approve 1件の#2993は約12分でした。

### B7 — hosted runner

ピークは11/29 17:35の**40ジョブ**でした。CPUテスト1,498ジョブの作成→開始はp50 2秒、p90・p95 3秒、p99 88秒、最大296秒。120秒超は10件で、すべてPR CIでした。同じ集計で11/29 12:50〜14:50の208/328件・最大1,290秒に対し、翌日の同時刻帯は0/71件・最大7秒でした。旧本文の28/121は抽出条件が分からず、比較には同じ集計を両日に適用した値を使いました。 [最大待ちのジョブ](https://github.com/Motoki0705/tennis-lab/actions/runs/46337519612/job/141581352597)

## 4. 改善案

| 優先 | 変更範囲と提案 | 効果・依存・リスク |
|---|---|---|
| B1 | **mainの失敗はgateの外で通知する。** `.agents/ops/ci_watch/` の収集・失敗署名を再利用し、mainのCIとKnowledge libraryの完了を受けて通知する。同じ失敗を集約し、該当テストが後続SHAで通った時点を回復として記録する。 | 検知目標は失敗結果から5分以内。再公開の例では、最初のmain失敗公表後に同じ原因で始まった3 attemptが通知の対象になる。取消SHAの結果は `unknown` として保持する。全SHAへの再実行はrunner負荷を増やし、最新SHAの成功は途中SHAの検証証拠を与えない。既存収集は[#1450](https://github.com/Motoki0705/tennis-lab/issues/1450)、通知・修復の旧作業は[#1452](https://github.com/Motoki0705/tennis-lab/issues/1452)・[#1490](https://github.com/Motoki0705/tennis-lab/pull/1490)。取得頻度は[#2692](https://github.com/Motoki0705/tennis-lab/issues/2692)と調整する。 |
| B6 | 規約違反を次のPR CI投入前に検出する。`scripts/ci_metrics/` と既存の境界検査から変更ファイルに効く検査を使い、shared memoryは生成・検査で日付基準を揃える。 | #2874相当の再公開をマージ前に検出し、日付不一致による13件・修正worker起動4件の再発ゼロを目標にする。日付境界では未来日拒否も検証する。境界検査の全repo巡回は[#1544](https://github.com/Motoki0705/tennis-lab/issues/1544)の設計を参照する。pytest自体の短縮は[#2609](https://github.com/Motoki0705/tennis-lab/issues/2609)、修正promptの上限は[#2896](https://github.com/Motoki0705/tennis-lab/pull/2896)の範囲。 |
| B7 | runner待ちが再び増えた場合に、記録専用pushの全CPU実行を見直す。`.github/workflows/ci.yml:88`、`.agents/ops/lib/knowledge_ci.py:249`、`scripts/ci_metrics/lanes.py:119` が候補。 | 記録専用mergeはmainのCPUテスト460ジョブ中200件、約48.7 runner時間を消費しました。全件が対象になった場合の削減上限は約43%です。直前のコードに全CPU成功の証拠があり、記録内の実行ファイルやテスト入力が影響しないことを確認できる差分に絞る必要があります。現状のqueue待ちならB1・B6を優先します。 |

## 5. 現在の律速として小さかったもの

現HEADのCI成功からmergeまでは、照合できた26 PRで中央値53秒、p90 2分49秒でした。正式レビュー本体も中央値6分12秒で、長い区間はレビュー結果が出た後にありました。11/30正午以降のhosted runner待ちは792 CPUジョブで最大8秒でした。

## 6. 再現方法と残件

`codex/parent-2891-issue-2891-ci` の `.worktree-outputs/i2891/README.ja.md` に実行順を記録しました。`collect_ci.py` がActions・PRのGETと固定mainのfirst-parentを収集し、`pr_scope.py` と `parent_ci_state.py` がPR・共有状態を照合します。`analyze_ci.py` と `compare_failures.py` が `metrics.json` と `failure_comparison.json` を生成します。**1,263 attemptのjob応答、失敗jobログ93件、#2874と#2993のcoverage artifact**を照合し、件数と時間内訳の合計を再計算しました。

残る確認は、5親以上が同時稼働した時間帯とB1の照合、原因未確定のmain失敗の切り分け、非同期通知の実運用上の遅延です。今回の成果物は指定worktree内の調査資料です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}