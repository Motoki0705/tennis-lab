# 担当: 待機対象の誤りを示し、確定処理が止まったrunを回収して、未送信の終端通知を再配送する

担当Issueの本文（目的・範囲・対象外・Acceptance checklist）に従って実装する。方式は、下の付録にある親 #3259 の調査担当 survey-runtime の報告のうち、「C — 終了イベント・停滞検知・復旧」と「検証と判断事項」を基本とする。

## 決定済みの方針（親の判断）
- 自動の介入は、表示、回収（終了と回収を確認できたrunだけ）、再配送に限る。常駐のwatchdog、旧monitorの自動再起動、経過時間による自動停止、新しい担当による実験の自動継続は実装しない。
- 状態管理の全面移行と共通DB化はしない。担当・委任・run・担当世代・受信経路のepochの照合は、この経路で使う識別子に限って共通化してよい。

## 前提（先行する子のマージで入った変更）
#3355（PR #3364、merge commit b5b126889bf995d5251f3146c8d77e01c4487448）で次が入った。重複させずに、この上に実装する。
- `worker_followup.terminal_notice` は、run_dir のある記録だけを対象にする。
- 自動再開の回数は系列ごと（`resumptions_at_start`、`automatic_resume_count`）。
- 起動前に拒否された予約は `reject_reserved_launch` で差し戻す。
- `stop-worker` は、停止を確定したrunの終端通知を保存・配送する（`inspect_manual` の停止経路）。
着手前に main を取り込んだ worktree であること（`git log` に b5b1268 が含まれること）を確認する。

## 進め方・判断の範囲
- 稼働中の親や他の親のstate（`[local path]` の実データ）には触れない。テストは隔離した一時stateで行う。
- 中断の注入位置は受入条件のとおり（result.json 保存直後、waiting 保存直後、配送の前後）とし、回収を2回実行しても結果IDが1件であることを示す。
- 送信結果が不明な通知は再送しない。未対応の結果として残す。
- 成果: ready PR（日本語、`Closes #<担当Issue>`、`Refs #3259`）。受入条件ごとの証拠を付け、最終報告にPR番号・完全なHEAD・検証結果を書く。

## 付録: survey-runtime の報告（2026-12-03、基準 47593f9）

**C は部分採用、F は現行の状態管理を活かした部分採用を推奨します。** C では、待機対象の取り違えを早く示し、runner の終了記録が残っているのに親側の確定処理が止まったケースを回収し、未送信が確認できた通知を再配送します。F では、この経路で使う担当・実行・配送の識別子と照合条件を共通化します。全面的な状態移行と、経過時間による自動停止は見送りを推奨します。

調査した `origin/main` と `codex/parent-3259-issue-3259-survey-runtime` の HEAD は `47593f914101d0d3266cf0983eb0c24bb27f79a8` です。作業ツリーに差分はありません。以下は、primary 担当の終了通知生成と再開予算の修正を先行条件とした報告です。

## 実記録の再集計

時刻はすべて 2026-12-02 JST です。結果を認識するまでの時間、資源枠待ち、実行時間を個別に集計しました。

| 事例 | 観測した時刻と内訳 |
|---|---|
| **#2702 修正ワーカーの終了通知漏れ** | 公開ログの第23ターンは **15:49:24.681 開始、16:14:01.229 終了**。手動の `run-primary-13.log` と同じ run で、runner は `completed`、回収済み、follow-up は `done`。その run の通知は0件。人間の照会を受け、**21:14:38.258** に親の確認コマンドが終了記録を発見した。結果が未処理だった時間は **5時間0分37秒**。 [公開ターン記録](https://github.com/Motoki0705/tennis-lab/tree/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/logs/parents/parent-2702/child-2702/d-71c56bd6917a44c7a1001efede2b151e/0023-resume) |
| **#2702 背景待機の消失とCPU枠待ち** | pre-push は **14:10:31** に登録、**15:31:51** に枠を取得、**15:33:09** に成功。枠待ち **4,879.674秒**、取得後 **約78.6秒**。理由は `7 reserved + 4 requested > 10 limit`。親は **14:54:18** にメモリ不足による背景待機の停止を報告した。判明しているのは親の報告時刻で、OS側の停止時刻と原因は未確認。独立した monitor の呼び鈴は **15:33:17** に会話に届いた。 |
| **#3101 待機対象の取り違え** | **01:41:40** の `--after-run` に、調査ワーカー自身の実行中の run が指定されていた。runner は **02:01:41.758** に回収済みで終了。後続 run がないまま **03:41:41** に待機が満了し、**03:41:50** に `inspect-worker` で `done` を確認した。終了から待機満了まで **約100分**。 [公開ターン記録](https://github.com/Motoki0705/tennis-lab/tree/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/logs/parents/parent-3101/child-3101) |
| **#3101 CPU枠待ちと第3段階** | #3219 の pre-push は **09:19:07** 登録、**10:39:56** 枠取得、**10:41:19** 成功。枠待ち **4,849.654秒**、取得後 **約82.2秒**。CPUとメモリの両方が制約だった。公開 final が宣言した #3200・#3202 の local job **21件すべて**に完了記録があり、枠待ちは延べ **2時間58分19秒**。並行した job を含む。第3段階は初回 run からマージまで **14時間30分57秒**、公開ログ14ターンの実行時間は延べ **2時間23分33秒**。 [PR #3219](https://github.com/Motoki0705/tennis-lab/pull/3219) |
| **#2702 長時間GPU実行の対照** | TRT16 診断は **09:34:24** に実行中のログがあり、完了レコードは **13:32:54** に `done`。同じ待機系列で **13:33:00** に親へ通知された。経過時間だけで異常と扱うと、こうした実行も検知対象に入る。 [PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197) |

## C — 終了イベント・停滞検知・復旧

現行の手動経路では、共通 runner が `result.json` と `final.md` を保存し、`run-worker` が終了・回収を照合して follow-up を確定します。自動再開系列の終端では、同じ親レコードの保存で通知を記録し、その後に呼び鈴を送ります。待機宣言がある場合は、systemd transient service が CI の固定HEADまたは固定 job ID を観測し、担当・系列・消費済みイベントを照合して継続します。dispatcher 管理下の親は `dispatch.jobs/events` と supervisor の再照合を使います。 `parent/manual_workers.py:1698`、`parent/worker_monitor.py:176,290`、`parent/worker_notifications.py:36`、`dispatcher/supervisor.py:1592,1812`

| 分類 | 現行の対策と、残る経路 |
|---|---|
| **実装欠陥 — runner 終了後の確定処理が失われる** | 手動起動の `run-worker` が終了・回収の照合と follow-up の確定を担当する。runner が結果を書いた後にこのプロセスが消えると、follow-up が `running` のまま残り得る。`wait-worker` は不整合を報告し、同じ担当からの再開は active 判定で拒否される。`waiting` 保存後、ログ公開処理を経て monitor を起動するまでにも中断区間がある。 `parent/manual_workers.py:1698–1758`、`parent/worker_wait.py:357–377`、`parent/worker_followup.py:89–103` |
| **実装上の欠落 — monitor 消失後の照合** | 起動拒否は呼出元が記録し、claim 後の異常終了は同じ systemd invocation の `ExecStopPost` が処理する。呼出元と終了処理の双方が失われた場合、手動担当の follow-up を独立して再照合する経路は確認できなかった。`resuming` には、観測の保存・継続指示ファイルの作成・再開予約の間に中断区間がある。復旧時はそれぞれの保存済み証拠が必要になる。 `parent/worker_monitor.py:68–123,335–389,501–505`、`dispatcher/supervisor.py:1812–1846`。 [systemd の終了処理](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html#ExecStopPost=) |
| **設計制約 — 保存済み通知の配送と受領** | 親Issue・session・担当世代を fence 内で照合し、受信経路は接続 epoch も検査する。Claude の `notified` は socket への書込み、Codex では queue の受理も含む。実際の対応は `inspect-worker`、`wait-worker`、明示 ack 等が同じ結果IDで記録する。経路なし・一時保留・送信不明でも `status` や対応hookから確認できる。worker 通知の `publish` は送信の再試行可否を保持せず、再接続時の `deliver_held` は掲示板投稿を対象にするため、経路復帰だけでは worker の呼び鈴が再送されない。 `parent/worker_notifications.py:71–111,136–189`、`board/parent_bells.py:87–148`、`board/lifecycle.py:15–39`、`board/display.py:427–469` |
| **設計制約 — 担当移動と新旧世代** | #3285 で、**保存済み**の未対応通知は元のIDと対応記録を保持して `handoff --accept` 先に渡る。`handoff_pending` への移行や担当世代の更新後、旧 monitor は対象から外れ、旧宛先への送信も拒否される。移動時点で**未確定**だった follow-up を後任が自動回収する経路は確認できなかった。親会話の再起動と担当移管、`tl` のコード世代切替は別の事象。旧世代の固定サービスには起動時のコードが使われる。 `parent/session.py:729–759`、`parent/notification_owners.py:12–60`、`parent/worker_monitor.py:159–174`、`runtime/board_activation.py:87–153`。 [PR #3285](https://github.com/Motoki0705/tennis-lab/pull/3285) |
| **運用上の問題 — 存在しない後続 run を待つ** | `--after-run` は指定 run の**次**を待つ。開始前から待機を張れるので、後続予約がまだ見えない状態は正当な場合もある。現在の run を待つ場面では引数を省略する。後続が未登録のまま待つ場合、現行CLIは満了まで対象不在を示さない。親が会話側で起動した待機の登録や生存も、共有状態には残らない。 `parent/worker_wait.py:97–130,274–287`、`parent-session/references/workers.md:40–48` |

**判別に使える証拠。** monitor の消失は保存済みの PID・boot ID・start ticks と systemd invocation、runner の終了は terminal 記録と回収証拠で判別できます。local job は `waiting_resources`、待機開始、CPU・メモリの理由を持ちます。training queue は FIFO 待ち・論理枠待ち・実行中・終端を持ちますが、現行 monitor は主に完了レコードを待ち、両者の途中経過を親へ提示しません。`worker-status` の最終活動時刻も、run の活動の鮮度までを示します。GPU 内の進捗を判定するには job 固有の進捗記録が要ります。既存の **10秒の観測周期、local の10秒・queue の60秒の完了記録猶予、CI の6時間期限**は目的が異なります。今回の事例から、新しい共通の停滞閾値や強制停止時刻は決められません。 `parent/local_jobs.py:632–660,740–804`、`parent/worker_wait_sources.py:24,159–218`、`parent/worker_monitor.py:53,207–287`、`worker_status/collector.py:299–329`

**採用順と受入条件**

1. **待機対象と停滞理由を提示する。** Skill の例を現在の run と起動前の待機に合わせ、CLI で「指定 run の終了済み」「後続の未登録」「予約済み」を区別できるようにする。既存の `worker-status` の検証済み読取と local job の理由を再利用する。低コストで #3101 の誤りに直接対応できる。受入は、現在 run の照会が即時に終わり、有効な起動前待機が維持され、誤った指定を満了前に識別できること。
2. **確定処理の回収と、未送信が確定した通知の再配送を加える。** まず CLI・接続復帰時の照合から始める。正しい run と回収を確認できた場合だけ、終端と既存形式の通知を同じ保存で確定する。配送は `parent_bells.deliver_result` と main CI の「送信前に試行を記録し、未送信の証拠がある場合だけ再試行する」方式を再利用する。送信結果が不明な通知は、既存の受理証拠を照合し、未対応結果として残す。中程度の変更で、複数世代の読み書きと手動・自律の境界の回帰検証が必要。受入は、中断と再実行を挟んでも結果IDが1件、後任に紐付く結果だけが見え、実行中 job や消費済みイベントが再起動されないこと。 [現行 main CI の通知仕様](https://github.com/Motoki0705/tennis-lab/blob/47593f914101d0d3266cf0983eb0c24bb27f79a8/.agents/ops/ci_watch/README.md#main-push-の監視) · [永続化と配送を分ける方式](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html)
3. **常時監視は別Issue候補。** 接続復帰や親の操作がない時間帯に、上記の回収対象がどれだけ残るかを計測して決める。必要なら、既存の user timer と有効世代の起動契約を使う読取専用の照合を先に試す。dispatcher の対象は管理下の job、main CI watch はCI、ops-report は事後集計なので、それぞれの責務を活かせる。全手動 run のサービス化や、自動停止・再起動を伴う watchdog は、起動経路・回収・権限の変更が大きい。先に測る指標は `run終了→記録→配送→受領→次の操作` の時刻、検知件数と誤報、照会負荷。

## F — 状態の正本と責務境界

| 構成要素 | 正本・書き手 | 読み手・派生情報・互換境界 |
|---|---|---|
| Launcher | `runtime/active` と世代 manifest を Supervisor が公開 | `tl` が検証済み世代と入口表を選ぶ。launch protocol と世代 flock が境界。 `native/README.md:137–187` |
| Native Supervisor | `activation.json` と `active` を更新 | `index.json` は再構成可能。`status.json` は更新周期の結果。常駐は区切りで入替え、transient は起動世代を使う。 `native/README.md:124–168,228–261` |
| 親CLI | GitHub の Issue・PR が要件・受入・マージの正本。CLI は実行根拠・委任・証拠を照合して操作 | `status`、launch plan、進捗コメントは参照・投影。外部I/O後に対象を再照合する。 `parent/README.md:5–12,84–90` |
| 担当台帳 | `registry.json`・`parents/<digest>.json` の担当・担当世代、`sessions/<digest>.json` の役割・要約 | 親CLI・dispatcher・cleanup が更新し、board・hook・Herdr が読む。v2 は索引と本体を照合し、分割保存はジャーナルで回収する。 `native/tl-registry/README.md:20–42`、`parent/README.md:14–57` |
| 掲示板 | `board/board.sqlite3` の名前・投稿・受信箱・掲示板配送 | Web・hook・Herdr が参照。v7 は親単位、v8 はセッション単位。投稿の宛先と親の操作権限は個別に照合する。 `board/README.md:672–715,739–768` |
| 運用通知 | worker は親レコード、レビューは progression、main CI は watch store が管理 | board は共通の送信経路。`notification_owners` が移管前の発生元を照合し、CLI・hook が現在の担当へ提示する。 `parent/notification_owners.py:12–60`、`ci_watch/notify.py:206–276` |
| worker follow-up | runner が実行・回収結果を保存し、親CLI／monitor が `manual_followup`・履歴・通知を保存 | 参照単位は子・worker・委任・系列・run。`wait-worker` と `inspect-worker` が照合する。 `parent/worker_followup.py:27–86,106–158` |
| hook | エンジン由来の会話ID・接続証拠から受信経路を更新 | 担当と未読は台帳・board から読む。Claude の SessionEnd、Codex の clear/resume、agy の入力時で契機が異なる。 `board/README.md:545–598` |
| Herdr | 現在の pane・端末と照合した表示先を保持 | `tl_*` ラベルは担当・名前・要約・未読の投影。単一担当時の旧キーを維持する。 `herdr_labels/README.md:8–26,133–149` |
| Dispatcher | 予定は `dispatcher/schedule.json`、予約・job・イベントは親レコードの `dispatch` | supervisor が更新。未受理予約と実会話を区別し、自律親は1担当。通信後は権限と job を再照合する。 `dispatcher/README.md:273–315,342–393` |
| Worktree | Git の登録・実体と、cleanup の `worktrees.json`・削除intent | cleanup が現在のプロセス参照を照合して対象担当を解除。削除の再実行と後任の再担当を両立する。 `worktree_cleanup/README.md:29–46,96–115` |
| Codex TUI | native root thread と rollout、v1 の clear/resume callback | callback は受信経路と表示を更新。`codex queue` の受理証拠と実際の処理は別に観測できる。旧TUIの clear-only 経路もある。 `herdr_labels/codex_terminal_clear.py:41–90`、`board/notifiers.py:73–133` |
| Training queue と local jobs | queue worker が `.training_queue/{jobs,running,control/completions}`、local job の service が `running.json`・`completion.json` を保存 | monitor は宣言された job ID の証拠を読む。GPU論理枠とCPU・メモリ枠は各実行基盤が管理する。 `parent/worker_wait_sources.py:159–239`、`parent/local_jobs.py:711–736` |

**#3101 の波及と正式レビュー。** 実際に波及したのは、親CLI、掲示板、Herdr、hook、運用通知、worktree期限処理、Codex TUI、dispatcher と Skill・README の契約です。最初の3本の正式レビュー17件を、各指摘の主な境界で数え直しました。

| PR | 指摘と結合 |
|---|---|
| **#3205／4件** | dispatcher 受理前の役割判定、旧世代更新後の役割・時刻・要約の陳腐化、引継ぎ時の前任要約の混入、親番号付き互換入口の私的パス出力。 [正式レビュー](https://github.com/Motoki0705/tennis-lab/pull/3205#issuecomment-7323120580) |
| **#3212／5件** | 索引と本体の不一致を見落とす認可、別Issueの回答の出典受理、v7→v8 移行後の旧受信経路、担当終了後の名前引退の遅れ、解除済み親番号からの別担当の改名。 [正式レビュー](https://github.com/Motoki0705/tennis-lab/pull/3212#issuecomment-7326738313) |
| **#3219／8件** | 引継ぎ待ちの main CI 通知の誤配送、未対応通知の移管漏れ、親番号省略時の複数 ack、clear 後の旧thread配送、resume callback の時間切れによる配送未確定、古い cwd による全担当解除、期限処理中断と再担当後の報告欠落、保存前の私的要約の検査漏れ。 [正式レビュー](https://github.com/Motoki0705/tennis-lab/pull/3219#issuecomment-7337670352) |

主分類は **対象・認可6件、版・接続の互換3件、移管・期限・派生状態5件、配送結果の確定1件、公開出力2件**。17件は先行3本の小計です。後続の #3273 は approve、#3285 は major 4件で、5本全体は **21件**でした。#3101 は5本ともマージ済みで、後続2本で互換世代の確認、実データ移行、分割保存の回収、通知引継ぎ、複数担当の実機確認まで実施されています。 [#3101 の全体受入記録](https://github.com/Motoki0705/tennis-lab/issues/3177#issuecomment-7366413168) · [PR #3273](https://github.com/Motoki0705/tennis-lab/pull/3273) · [PR #3285](https://github.com/Motoki0705/tennis-lab/pull/3285)

**F の変更範囲は C で触る境界に絞ります。** 発生元の親・委任・run、受領できる現在の担当世代、実行コードの世代、受信経路の接続 epoch を既存フィールドで照合し、各状態の書き手を限定します。まず現行 reader と旧形式のfixtureで契約を固定し、次に C の再照合・再配送へ適用します。受入は、同一セッションの別担当への誤配送・誤ackが0件、途中移管と旧世代の遅延書込みで後任の状態が維持され、未知・欠落した証拠に理由が付くことです。通知基盤全体の統合や共通DBへの移行は、3系統の受領規則と旧世代を同時に変更する負担が大きく、今回確認した問題への費用対効果が低いと判断しました。

## 検証と判断事項

- 既存の隔離E2Eを **4件、41.18秒**で確認しました。対象は `test_already_ended_returns_without_wait_or_state_writes`、`test_worker_result_failed_delivery_reappears_in_next_cli_response[route_unavailable]`、`test_monitor_start_or_exit_failure_notifies_the_parent_once[killed-after-ready]`、`test_handoff_inherits_pending_review_and_worker_receipts` です。設定・runner・配送は既存fixtureで隔離しました。
- #3101 の保存済みレコードを読取り、偽時計で当前 run を `--after-run` に指定した場合の **124／後続なし**を再現しました。同レコードのコピーと模擬livenessで、runner 終了済み・controller 消失時の **`followup_controller_unconfirmed` と再開拒否**、引継ぎ待ち・担当世代更新後に旧 monitor が対象外になることも確認しました。次のE2Eでは、`result.json` 保存直後、`waiting` 保存直後、配送前後の中断をそれぞれ注入し、同じ結果の回収・再照合を2回実行するのが最小です。実ホストの再起動、Claude/Codex 実機での再配送、導入後の誤報率は未確認です。
- **親の判断が必要になるのは自動介入の範囲です。** 初回は状態の提示、終端の回収、未送信が確定した通知の再配送までを推奨します。旧 monitor の自動再起動や、新しい担当による実験の自動継続まで許可する案は、監視喪失の発生率と、既存 job の生存・消費済みイベントを照合できることを確認してから判断するのが妥当です。

照合に使った非公開stateは `[local path]` 以下の `parents/cbeebf05862cab170f3fb544d49d44b59cff94b47b1076077a6fd330af67ad66.json`（#2702）、`parents/3f6d4645c1b616cef399fdee266542d0ca338f0451ea23a58b7eb93c306b6994.json`（#3101）、`progressions/parent-3101-*[local path]`、`local-jobs/*_codino-knowledge-node-prepush/completion.json`、`local-jobs/*_pr3219-prepush/completion.json` です。親の検知時刻は各親レコードの会話に対応するローカル記録、#2702 の手動起動との対応は `[local path]` で照合しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}