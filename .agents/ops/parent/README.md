# 親セッションCLI

親AIの手順と状況別の参照先は [parent-session](../../skills/parent-session/SKILL.md)。

## 応答から続ける

`tl parent --parent N inbox` は、担当と、ワーカー結果・レビューの判断待ち・人間の回答・残件を1回の読み取りで返す。本文・履歴・監査記録の詳細は `status`、`merge-status --run-id RUN`、`receive-worker --result-id ID --details` で確認できる。

`next_actions` の各項目は、操作の目的を示す `purpose` と実行コマンド `shell` を持つ。`required_input` がある操作には記入した入力を渡す。`agreement-template`・`create-child-template`・`acceptance-template` は、現在のIssue・直属の子・確認済みの証拠から `input` と `facts` を返す。判定や人間の元発言は内容を確認して記入する。入力のJSONは `--spec -` で標準入力から渡せる。

拒否の応答は `error`・`reason`・`applied`・`repair`・`next_actions` を持つ。入力の不足や依存先の誤りがあるときは `facts` に修正対象を返す。未適用の台帳競合は新しい観測で最大3回試す。書き込み済みの場合は、その操作の保存済みの識別子で安全に照合できる範囲を続ける。担当世代の変更、適用の不確かさ、競合の継続は応答へ出す。

## 責務と状態の正本

| 保存先 | 管理する事実 |
|---|---|
| GitHub Issue・PR | 要件、正式な親子関係、受入条件、closing対象、マージ結果。書式は [issues](../issues/README.md) を参照。 |
| ローカル `parent-sessions/` | `registry.json` と `parents/` が担当・世代・委任を保持する。`sessions/` がセッションの役割と表示要約を保持する。runと自動進行には固有のIDを使う。[state.py](state.py) |
| 証拠用Issue | 機械イベントと人間の元発言への参照。保存先のbindingと公開再送を照合する。[evidence.py](evidence.py) |
| ワーカー・親のログ | [ワーカーの各ターン](../worker_logs/README.md) と [親の判断](../decision_logs/README.ja.md) を別々に保存する。 |

## 実装結果のレビューと受入

`delegate` で委任し、`receive-worker` で結果を受領する。`review-request --prs PR` が対象HEADの検証結果とPR本文を正式レビューに渡し、レビューからマージ後の確認まで進める。委任・依頼の `--reason` は操作と同じ判断ログに残る。

`acceptance-template` は機械照合した `facts` と、その時点の合意に対応する `input` を返す。`input.acceptance` の各判定と根拠を埋め、手動親は `release --ended --spec`、自律親は `workflow-report --spec` へ渡す。[全体受入の手順](../../skills/parent-session/references/finish.md#全体の受入)

公開待ちは `status.remaining_publications` と終了時の `publication_exit` に出る。[自動回収の運用](../worker_logs/README.md#通常操作と自動回収)

## セッションの要約と担当一覧

```bash
tl parent summary --text "推論時間の検証"
tl parent assignments
```

`summary` は、現在のセッションに担当中または引継ぎ待ちの親があるとき、表示幅24桁以内の要約を保存する。
`--parent N summary --text …` も同じ要約を更新し、指定した親の active な所有を照合する。
要約は保存前に表示用の公開可否を検査する。`register`、`handoff --accept` の `--summary` も同じ制約を使う。
要約と役割の非公開レコードは `sessions/<digest>.json` に保存する。
digest はセッションのroot identityをUTF-8のJSON文字列として符号化したSHA-256。
レコードは `version: 1`、`mode: "manual" | "autonomous"`、`display_summary`、UTCの `updated_at` を持つ。
dispatcherの受理直後は、要約が未入力なら `display_summary` は `null` になる。

`register` と `handoff --accept` は、受け取るセッションに保存済みの要約があればそれを使う。
新しい受領者に要約がなければ `--summary` が必要になる。同じ所有者が担当を再取得する場合は、その親記録に保存された旧形式の要約も使える。
`status` は親記録の所有者に対応する要約を返す。
移行された担当やdispatcher受理直後の自律親で保存済みの要約が空の場合、`status` は `display_summary: null` と `display_summary_reason: "missing_legacy"` を返す。Herdrは名前・担当番号・未読を表示する。
旧記録の要約に私的な値が含まれる場合は `display_summary: null` と `display_summary_reason: "summary_contains_private_text"` を返す。
Herdrとの互換のため保存する親記録の `display_summary` には、所有者のsession・generation、最後に同期した要約とセッション記録の `updated_at` を `display_summary_projection` として添える。
旧CLIが同じ所有者の親記録だけを更新し、セッション記録がその同期時点のままなら、更新後の親記録の値を使う。
同期の根拠がなく値が競合する場合や双方が変わって更新順序が不明な場合は、`display_summary: null` と `display_summary_reason: "summary_update_order_unknown"` を返す。
旧CLIによる担当変更で親記録の要約の所有者を確認できない場合は、`parent_summary_owner_unknown` が理由になる。現在の所有者が要約を明示して解消できる。

`assignments` は、指定された状態ディレクトリから現在のセッションの全 `active`・`handoff_pending` を集める。
各行に `repo`、`parent`、`status` と、検証済みGitHub履歴から計算した `phase`
（`assigned`、`checking`、`agreed`、`autonomous`）を返す。
`assignment_updated_at` は登録・受領・引継ぎ申し出・解除・終了と同じ保存で記録する。
`assignment_binding` のsession・generation・statusがすべて現在の担当と一致した場合に `owner_mode` と `assignment_updated_at` を使う。
古い担当の時刻が残っている場合は `assignment_updated_at: null` と理由 `assignment_timestamp_owner_mismatch` を返す。
`assignment_updated_at_source` はローカルに記録済みなら `registry`、旧記録と同じ担当世代の検証済みコメントから得た場合はそのURL。
時刻を確認できない場合は `assignment_updated_at: null` と `assignment_updated_at_reason: "missing_verified_assignment_timestamp"` を返す。
GitHubとの通信中はregistryのロックを解放し、返す前に担当集合と担当世代を照合する。変化があればコマンドの再実行を求める。
要約更新と担当一覧の `runtime` には `mode` と、有効世代で実行した場合の `generation`・`source_sha` を返す。

担当の確定時に親記録へ `owner_mode` を保存する。自律親の証拠は `AGENT_RUNTIME_RUN_DIR` と
`AGENT_RUNTIME_TASK_ID`、registryのdispatcher予約・親job、保存済みrunner契約とroot IDを照合して確認する。
`--dispatcher-state-dir` を省略した場合も、保存済みjobの状態ディレクトリを照合する。
runner環境の片方が欠けている場合、保存済みの自律親にrunnerの参照が無い場合、照合が失敗した場合は担当の追加を拒否する。
両方の環境変数が無い場合も、受理前の予約と親jobにあるrunner記録からroot IDを照合する。照合対象の起動済み予約を確認できない間は、担当の追加を拒否する。
`controller_mode="handoff"` の親も、引継ぎ先のセッションの役割を保存する。
手動セッションは掲示板のschema 8への移行後、`register` と `handoff --accept` で担当を複数取得できる。担当数に上限はない。自律セッションは受理した親1件を担当する。
移行済みの既存担当に役割の記録がなければ、追加取得と同じ保存で、照合した役割を既存の担当世代に結び付ける。
排他と担当世代はrepo・親番号ごとに照合する。`release` と `handoff` は指定した親だけを操作する。残る担当には同じセッションの名前と要約を使う。[名前の寿命](../board/README.md#名前とライフサイクル)

## 掲示板と表示の入口

親AIは掲示板とHerdrの担当表示も親CLIから使う。`parent board <操作>` は [board](../board/README.md)、`parent display <操作>` は [herdr_labels](../herdr_labels/README.md) の各パッケージのCLI（`__main__.py`）へ、操作名以降の引数をそのまま渡す。出力と終了コードも各CLIと同じで、親CLIは引数の解釈・標準入力の読込・出力の加工を行わない。

両者は担当を実行環境のidentityと `XDG_STATE_HOME` から決める。共通引数（`--repo`・`--state-dir`・`--dispatcher-state-dir`・`--parent`）を操作名の前に付けると、終了コード2で拒否する。親番号の照合は `parent display sync --parent 123` のように各CLIの引数で渡す。共通引数の解析は操作名より前だけを読み、後ろの引数は省略形に見えても委譲先が解釈する。

各パッケージのCLIは、この委譲の実装と試験のために残す。Claude・agyのhookは各パッケージのhookスクリプトを直接起動する。親AIへの案内には各パッケージのCLIを使わない。

## 証拠用Issueのクローズ

[Close parent evidence](../../../.github/workflows/parent-evidence-close.yml) は、手動操作や PR マージに伴う GitHub の `issues.closed` イベントで起動する。
証拠用Issueは、リポジトリ所有者が発行し、単独の `parent-evidence` ラベルと同じリポジトリを指す `parent-evidence:v1` マーカーを持つものを照合する。
親を指定する処理は、証拠用Issue本文の親への参照から GitHub が作る `cross-referenced` イベントを対象の親のタイムラインで調べ、ラベル付き一覧の候補番号と照合する。両方で紐付けが一意で、親の現在の状態が `closed` なら、対応する証拠用Issueを閉じる。クローズ後もコメントの permalink と親CLIの履歴から同じ証拠を読める。

親のクローズ後に作られた証拠用Issueや、イベントで処理されなかった分は `parent evidence-close` で照合できる。既定は dry-run で、`would_close` に親と証拠用Issueの番号、発行者、親のクローズ日時を表示する。

```bash
tl parent evidence-close
tl parent evidence-close --apply
```

`--apply` はその時点の状態と紐付けを照合する。一括処理ではラベル条件を付けない全 Issue 一覧とラベル付き一覧を照合する。`--parent` を操作名の前に指定すると親1件だけが対象になり、タイムラインとラベル付き一覧の両方に候補がなければ `no_binding` を返して正常終了する。
照合元の候補番号が一致しない場合は `binding_listing_mismatch` と終了コード `3` を返す。ワークフローは同じ親を15秒後と、その45秒後に再照合する。API エラーと、`--parent` で指定した親の確認済み重複は終了コード `2` を返す。

## 排他とI/O

担当変更と掲示板配送は同じownership fenceを使う。取得順は操作lock、ownership、registry。GitHub・runnerへのI/O中はregistryを解放し、復帰後に担当・対象記録を照合する。読取はsnapshotを使う。版移行と競合時の再検証は [state.py](state.py)、GitHubの取得範囲とキャッシュ境界は [github.py](github.py) を参照。

証拠用Issueの作成直後は、POST応答のIssue番号をjournalに保存し、番号を指定して取得した結果と照合する。
ラベル付き一覧への反映前でも、直接照合が成功し、一覧に競合する紐付けがなければ確定できる。

`receive-worker`・`wait-supplement` とレビュー・マージ操作の `--wait` は、起動した[runtime世代](../native/README.md)のまま終了まで待つ。mainの更新は待機を中断しない。中断した待機は、保存済みのrun・監視・進行記録から同じ操作で再開できる。
待機するCLIが終了した後も、[隔離されたマージcontroller](../review/README.md#実行と保存) は進行を続ける。`receive-worker --run-id RUN` で同じ進行の次の未受領イベントを待てる。

状態ルートは実ディレクトリを指定する。状態ルートと `parents/` は実行ユーザーが所有し、上位は root または実行ユーザーが所有する。
状態ディレクトリ本体と状態ファイルにはグループ・その他への書込み権限を与えない。
上位ディレクトリのグループ書込みは、その他への書込み権限がなく、実行ユーザーが所有し、
ディレクトリのグループが本人だけの主グループであることを主・補助メンバーの照合で確認できた場合に許可する。
`/tmp` のようなその他も書込み可能な上位ディレクトリは、sticky bit がある場合に許可し、次のパス要素の所有者を照合する。
registry lock と読み書きは同じディレクトリに固定し、名前が別の実体を指したら処理を中止する。
読み書き、再検証、v1/v2、移行の契約は [tl-registry](../native/tl-registry/README.md) にある。

## ワーカーの起動と受領

手動親と自律親は `delegate --child N` を使う。基準commitの専用worktreeを準備し、起動記録を確認して `launch_state: started` を返す。
`applied` は実際に保存・確認した範囲を示す。起動証拠を確認できない場合は元の予約やrunと `next_actions` を返す。
作成済みworktreeの予約だけを行う場合は `--reserve-only --branch BRANCH --worktree PATH` を指定する。

`receive-worker` は判断待ちと直近の結果を優先して1件受領する。レビュー依頼の応答が返す `--run-id` 付きの操作で、その進行を待てる。過去の完了は `--run-id` または `--result-id` で取得できる。 [レビュー進行の通知](../review/README.md#手動親への通知)
`event` は結果ID・終端種別・PR番号と完全HEAD・検証結果・自動再開の要約を持つ。長い最終報告は先頭を表示し、応答の `--details` 付きの操作で全文を取得できる。
旧版の報告に構造化された検証結果がない場合は `verification_source: unconfirmed` を返す。
担当名・子番号・結果IDで対象を限定でき、`--timeout` の時間満了（終了値124）の後は同じ操作で待てる。
自律親は `--park` で休止を記録し、応答の `workflow_report` を親ターンの最終文に返す。

手動の終端通知と受領は同じ結果IDを使う。出力後に担当世代を照合して対応済みにする。
呼び鈴の配送と受領は別に保存する。結果IDを明示すれば応答を再確認でき、受領済みの応答には `status: already_received` が付く。

手動の起動サービスと待機監視は起動元のruntime世代で動く。自律側はdispatcherで保存した予約と系列を引き継ぐ。
`delegate --resume --result-id ID` は受領した結果に継続を結び付け、終了と回収を照合して同じセッションに指示を渡す。応答を失った場合は同じ結果IDと同じ入力で再送する。
レビュー進行が作成ワーカーを自動修正に使った後は、`worker-diagnostics --child N` の `worker_result_id` を `delegate --resume --result-id ID` に渡す。担当名が複数あるときは両方の操作に `--worker NAME` を付ける。手動ワーカーの修正起動記録が `starting` のままでも、ランナーの終了・回収と修正依頼の一致を確認できればIDを返す。dispatcherが起動前に予約を取り消した場合は、照会に予約と `resume_source_job_id` が出る。停止理由を解消した後は、その再開元のIDで続行できる。以前の結果IDが最新ターンと一致しない場合は、応答の `next_actions` にある対象ワーカーの照会を行う。

マージ済みの子にも同じセッションで続きの実装を依頼できる。続きのPRは、既存のworktreeと同じリポジトリ・ブランチから作成し、子を閉じる指定を付ける。同じ子を閉じる開いているPRは1本までで、レビュー進行は指定されたPRへ修正を直送する。
通常の手順は [ワーカーの委任と受領](../../skills/parent-session/references/workers.md#委任と受領) を参照する。

## 自動再開の上限

初回起動、`--resume`、`--replace-session` から始まる各系列で、自動再開は10回まで。`followup.auto_resumes` はその系列の自動再開回数を返す。消費済みの queue・local イベントは委任の間保存し、手動起動で上限が回復しても再消費しない。起動前の拒否や取消が確定した自動再開では、その予約で追加したイベントを差し戻す。旧形式の記録では、次の手動起動までは保存済みの累積回数を判定と表示に使う。

## 引継ぎ時の運用通知

`handoff --accept` は、対象親の進行・ワーカー結果・main CIの未対応分を受領側に引き継ぐ。元の配送キーと対応済みの記録を保持し、受領側の担当世代で提示・受領を照合する。`status` で `progression_notifications`、`worker_results`、`main_ci_pending` を確認できる。掲示板の投稿の寿命はセッションの名前割当に従う。[レビュー進行](../review/README.md#手動親への通知) · [main CI](../ci_watch/README.md)

## 計測（PARENT_METRICS_FILE）

`PARENT_METRICS_FILE=<path>` を指定した場合に限り、コマンド1回ごとに1行のJSONを追記する（`0600`、`O_NOFOLLOW`）。
指定がない（空を含む）と、入口の最初の文が読む2つの時計のほかは時計を読まない。入口の `runtime.entry.run` は `metrics_env` で有効かを最初に判定し、無効ならmetrics moduleをimportせず、frameも足さずに実装を動かす。起動の検査・状態lock・`read_state_text`・HTTPの交換も、無効なら時計を読まない。
本文・URL・Issue/PR番号・repo名・path・引数・session IDは記録しない。endpoint・subprocess・lockは固定の分類名だけを残し、分類にない値は `other` にする。
schema 2（[metrics.py](metrics.py)）は、v1の項目（`elapsed_seconds`・`github_seconds`・`github_requests`・
`lock_wait_seconds`・`cache_hits`・`conflicts`・`attempt` など）をそのまま残し、次の項目を追加する。
GETの送信数とstatus別の件数は [条件付きGET](../issues/README.md#条件付きgetとjobログ明示利用する追加api) を参照する。

| 区分 | 項目 | 内容 |
|---|---|---|
| T0 | `launch_seconds`・`launch_source`・`startup_cpu_seconds` | 起動から入口の最初の文までの時間と、その間のCPU時間（interpreterの起動）。`tl` が設定する `TL_RUNTIME_LAUNCH_NS`（CLOCK_MONOTONICのns）があれば `tl_runtime`。なければ（`tl` を通さずに起動環境を渡した試験やbenchmarkの開発起動）`/proc/self/stat` の開始時刻から求め、`proc_stat` とする（10 ms単位）。値が不正なら計測を始める前に失敗する |
| T1–T3 | `phases` | `entry_import`・`runtime_validate`（`runtime.entry.require()` による起動環境の検査）・`metrics_import`・`implementation_import`・`parser_build`・`argument_parse` の各区間の壁時計とCPU。metrics moduleは、起動の検査が通った後に `runtime.entry.run` がimportする |
| T2–T8 | `components`・`unattributed_cpu_seconds` | 名前付き区間（`import`・`registry.*`・`github.*`・`state.serialize`・`subprocess.*`）ごとの回数・壁時計・CPU。入れ子の区間では、内側の時間は内側の区間だけに数える。`import` は `sys.meta_path` の先頭のfinderで、まだ読み込まれていないmoduleの検索・生成・実行だけを測る。回数は実行したmodule数。有効時の `runtime.entry.run` はコマンドを `run_on_own_stack` の上で動かし、計測の枠がCPython 3.11のframe stackのchunk境界をずらして短いコマンドのCPUを増やさないようにする（理由はdocstring）。残りはプロセスのCPUから区間と起動の分を引いた値 |
| T4・T8 | `files` | state fileの読取を種類別（`registry_index`・`registry_record`・`progression_state`・`other.<拡張子>`）に記録する。件数・bytes・秒・最大bytesと、256 KiB以上の件数・bytes。進行状態（`merge-status`・`merge-continue` が読む `progressions/<run>/state.json`）は `read_observed_text` を通る |
| T5 | `locks` | `<lock名>:ex`・`<lock名>:sh` ごとの取得回数、待ちと保持の時間（合計と最大）、終了時に保持していた数。lock名は `registry`・`operation`・`ownership`・`ops-control`・`controller`（進行のcontroller）・`pr-lease`（PRの進行lease）で、ほかは `other`。v1の `lock_wait_seconds` は従来どおり状態lockの排他待ちの合計 |
| T6 | `github_endpoints` | `"<METHOD> <route>"` ごとの要求数・秒・受信bytes（伏字処理の前の長さ）・status別の件数・rate limitの件数と、応答が告げた待ち秒（`Retry-After` か `x-ratelimit-reset`。指数backoffは0）。rate limitは要求の種類によらず数え、再試行とエラーの返し方は変えない。routeは [metrics.py](metrics.py) の `_GITHUB_ROUTES` の固定の分類で、`:repo`・`:n`（数字）・`{name}`（1区画）・`{path}`（残り全部）の位置に値を残さない。どれにも合わなければ `other`、署名付きログは `download` とする |
| T7 | `subprocesses` | 固定のprogram分類（`git <既知のsubcommand>`・`python -m <既知のmodule>`・`python <既知のscript>`・`python -c`・`tl <入口名>`・既知の実行ファイル名）ごとの件数、生存秒、回収した子のCPU。`tl` の入口名は、動いている tree の [entries.json](../runtime/entries.json) にあるものだけを残す。分類にない名前は `other`（`git other`・`python -m other`・`tl other` など） |
| T9 | `resources` | `peak_rss_kib`（VmHWM）、自身と子のgetrusage（user・system・max RSS・context switch・fault・block I/O）、開始時と終了時のCPU PSI |

テストなどで `main()` を直接呼ぶと、入口からの時間軸がないので `entry` が `false` になり、T0〜T2は `null` になる。
並行した複数の親による負荷の計測と、cProfileによる関数単位の内訳は [parent_profile.py](../../../tests/benchmarks/agents_ops/parent_profile.py) で行う。
fake GitHubに対して各コマンドを実行し、条件ごとのp50/p95と部品別のCPU時間を集計する。

`create-child`・`review-request`・`review-preflight`、明示的なログ公開、引継ぎ・担当終了・`merge-knowledge` の `wall_breakdown_seconds` は、引数解析後の `elapsed_seconds` を次の4区間に分ける。

| キー | 区間 |
|---|---|
| `github` | 認証取得、HTTP、JSONの無害化と解析、通信の再試行待ち、比較オブジェクトのGit fetch |
| `lock_wait` | 観測したregistry・操作・公開journalなどのlock取得時間。保持時間は `locks` に記録する |
| `publication` | ワーカーログ・判断記録・証拠コメントの公開。ワーカーログの掃き出しには担当照合と結果保存も含む。区間内のHTTP・Git・gh・registry操作の時間を含み、lock取得時間を差し引く |
| `local` | 残りの壁時計。状態の照合、判断記録のローカル捕捉、制御プロセスの起動など |

`phases` の `review_prepare`・`review_start`・`review_wait` は、レビュー依頼の照合・登録、制御プロセスの起動、`--wait` の各経過時間を含む。これらの計測は `wall_breakdown_seconds` と重なる。

`subprocesses.tl-registry.seconds` は子プロセスの生存秒で、操作中に外部I/Oをしている間も進む。registryの起動・要求応答は `components.registry.start`・`components.registry.ipc` で確認する。lockの保持秒には外部I/Oなどの処理も含まれる。

同じホストで、比較する実装の版と入力条件を固定する。`review-request` は `--wait` なしとし、新規依頼と既存runの再利用は各々のファイルに記録する。`create-child` も新規作成と再送は各々のファイルに記録する。親子の件数、公開待ちのログの有無、lock競合の状況を記録し、同じ条件で版ごと・コマンドごとに3回測る。各操作で `PARENT_METRICS_FILE` にその版のファイルを指定し、完了後に集計する。成功回の中央値と他の終了値の件数が出る。

```bash
.venv/bin/python tests/benchmarks/agents_ops/parent_profile.py \
  --wall-metrics "$before_metrics" "$after_metrics"
```

レビューの節目で未公開ログがある条件は [worker_log_publication.py](../../../tests/benchmarks/agents_ops/worker_log_publication.py) で再現できる。5委任の公開を一時bare remoteとfake GitHubに対して行い、`--output` 内の `metrics.jsonl` を同じ方法で集計する。

## 実装の入口

- [session.py](session.py) と [execution.py](execution.py) が担当と実行根拠を照合する。
- [launch.py](launch.py)・[manual_workers.py](manual_workers.py)・[development.py](development.py) が委任予約、手動実行、dispatcherとの接続を扱う。
- [local_jobs.py](local_jobs.py) は、GPU不要の長時間ローカルコマンドを独立したsystemd user transient service（`tennis-lab-local-job-<job_id>`）として実行し、`PARENT_LOCAL_JOBS_DIR` または `<state_dir>/local-jobs/<job_id>/` に実行記録・ログ・完了記録を保存する。
- [worker_monitor.py](worker_monitor.py) は、起動元と同じruntime世代の `tl --generation <id> parent-worker-monitor` をsystemd user serviceとして起動する。queueの終端ファイルから60秒以内、`local` jobのプロセス消滅から10秒以内に完了記録を観測できなければ、`receive-worker` に失敗理由を返す。
- [review_handoff.py](review_handoff.py) が [マージ自動進行](../review/README.md) へ渡す。
- [completion.py](completion.py) と [improvements.py](improvements.py) が全体の受入・次回改善を記録する。改善提案の期限処理は [systemd](systemd/) にある。

`delegate` の `capacity_deferred` は起動前の容量拒否。原因解消後は同じ委任で起動できる。自動再開で容量を確保できないときは待機または親判断の理由に現れる。

## ローカルjobの資源枠

`tl parent-local-jobs start` と [pytestラッパー](../pytest_locked.sh) は、LinuxのユーザーIDごとに `/run/user/<UID>/tennis-lab-local-resources/` のCPU枠とメモリ枠を使う。worktree、runtime世代、job記録先やXDG設定が異なっても同じ枠を参照する。ユーザーのruntimeディレクトリを開けない場合は理由を返す。テストでは `TL_LOCAL_RESOURCE_TEST_DIR` に一時ディレクトリを明示できる。

枠に収まるjobは同時に走る。前景pytestは専用のプロセスグループを使い、監督プロセスが残存する子を回収する。detached jobはcgroup v2のuser serviceで走る。記録したプロセスグループまたはcgroupが空になるまで予約を維持するので、制御プロセスが強制終了しても、残存workerがいる間は枠を使い続ける。手動のpytestを資源調停に参加させる場合はラッパーを使う。

```bash
bash .agents/ops/pytest_locked.sh tests/unit/agents_ops -n 4 -q
tl parent-local-jobs start --name agents-tests -- .venv/bin/python -m pytest -n 4 -q tests/unit/agents_ops
tl parent-local-jobs status "$job_id"
```

- ホスト初期値は論理CPU数から2を引いた枠（最小1）と、物理RAMの3分の2をMiBに切り捨てた枠。12 vCPUならCPUは10枠。枠を調整する場合は、共有ディレクトリの `limits.json` に正整数の `cpu_slots` と `memory_mib` を置く。runtimeディレクトリが再作成されたときは設定を置き直す。
- 直接の `pytest`、`python -m pytest`、ラッパーの呼出しはxdist worker数をCPU枠とし、1 workerあたり2048 MiBと制御プロセス用1024 MiBを見積もる。直列実行では1枠を使う。ラッパー既定は枠内の最大4 worker。`auto`・`logical` はxdist既定と `PYTEST_XDIST_AUTO_NUM_WORKERS` から求め、枠内に収める。計画済みのworker数は `-n` で実行引数に渡すため、detached jobが旧worktreeのラッパーを直接呼ぶ場合にも適用される。`--tx`・`--px` は理由を返して拒否する。
- 直接の `python -m scripts.ci_metrics.prepush` は、内部で直列pytestを実行するため1枠・3072 MiBを見積もる。内部のラッパーは外側の予約を使う。
- その他のコマンドは最大4枠と9216 MiBを初期見積もりに使う。`--cpu-slots` と `--memory-mib` で指定できる。パイプや複合コマンドを `--shell` で実行するときは、同時に動く子プロセスの合計ピークを見積もる。内側のpytestラッパーは外側の予約を使い、単独でその予約を超える要求を拒否する。枠は投入時の見積もりで、プロセスの実使用量は可変。
- 枠待ち中も `start` はjob IDを返す。`status` は `state: waiting_resources`、要求量と `resources.wait_reasons` を表示する。状態は `running.json` に、待機理由は `output.log` にも記録し、`completion.json` に残す。枠より大きい要求は実行前に失敗し、理由をjob記録に残す。

### 資源枠の前後比較

1. 同じホスト、テスト対象のcommitとnode群、venv、スレッド設定で `-n 8` 1件と `-n 4` 2件を用意する。改善前のCLIソースと改善後のCLIソースを別のcheckoutに固定し、各回で3件を続けて投入する。実行時のcwdは両回で同じテスト対象checkoutを指定し、記録先は回ごとに分ける。

   ```bash
   PARENT_LOCAL_JOBS_DIR="$records" tl --dev "$cli_checkout" parent-local-jobs start \
     --cwd "$test_checkout" --name peak-8 -- .venv/bin/python -m pytest -n 8 -q "${nodes[@]}"
   # -n 4 の2件も、それぞれの名前と対象ノードで直後に投入する
   ```

2. 投入前から全件終了まで、同じ採取間隔で時刻、`/proc/loadavg`、`/proc/pressure/cpu` と `memory`、`/proc/meminfo` の `SwapTotal`・`SwapFree`、`/proc/vmstat` の `pswpin`・`pswpout` を記録する。並行workerやqueueの稼働数も記録し、開始時のload・PSI・swapや並行負荷がそろわない回は参考値として残す。 [Linux PSIの仕様](https://docs.kernel.org/accounting/psi.html)
3. 各回で最初の `meta.json` の `started_at` から最後の `completion.json` の `finished_at` までを測る。全件の終了コードを照合し、その区間のCPU PSI `some` のピーク（`avg10`）と `total` の増分、swap使用量のピークと開始時からの増分を比較する。
4. 同じ監視サービスを両回で観測する。投入前・ピーク時・終了時に `systemctl --user show <unit>` の `ActiveState`、`Result`、`MainPID`、`NRestarts` を保存する。区間中のunit journalとcgroupの `memory.events` の `oom_kill` の増分を照合し、監視の終了が正常完了かOOM停止かを確かめる。

## agyの手動親

手動起動したAntigravity CLIの対話ルートで `register`、`status`、`agree`、`delegate`、`receive-worker`、`handoff`、`release` などの手動親操作を使える。
ホスト側の `run_command` から実行すると、[共通identity](../lib/identity.py)が環境の会話IDを
単一の前景TUI祖先とその排他ロックに照合する。[agy_session.py](../lib/agy_session.py)はさらに
そのTUIのローカル読み取りRPCでルート会話IDと実行trajectoryを照合する。
子会話を別paneで開き直した場合も、ルートの確認に通らなければ担当操作を拒否する。
print、ACP、入れ子、子agent、workflowからの担当操作、ホスト祖先を確認できないterminal sandboxや `setsid ... &` で切り離したシェルは対象外。
担当登録・引継ぎ受領に使う起動と再開の手順は[手動親ランチャー](../herdr_labels/README.md#agyの手動起動と表示)を参照。
担当後は共通の[委任と受領](../../skills/parent-session/references/workers.md#委任と受領)を使う。
agyの識別情報がある `status` は、ホスト祖先・会話ロック・trajectoryの照合異常をエラーとして返す。
自律親の起動範囲は[dispatcher](../dispatcher/README.md#担当実行枠中断復旧)を参照。

## 改善提案の期限

期限処理は日次jobとしてcheckoutを固定する。手元でhelpを読む場合も、repoのcheckoutで同じ入口を使う。

```bash
tl parent improvement-expire --help
```

末尾を `--dry-run` にすると期限対象を確認できる。作成から7日経過した未取り出しのopen提案を `not_planned` で閉じる。日次unitの導入・有効化は [ops control](../ops_control/README.md) の `proposal-expiry` を使う。

## 親運用フィードバック

`2026-12-04T00:00:00+09:00` を起点とする3日間の半開区間ごとに、集約Issueを1件持つ。
期間は本文先頭の `parent-feedback:v1` マーカーの `period_start` / `period_end` が識別する。
項目・共感・取り組み先の正本は各Issueの `parent-feedback-event:v1` コメント。
親とタイマーは同じGitHubアカウントで動かす。CLIが認証しているアカウントのIssueとコメントを採用し、親はマーカー中の親Issue番号で識別する。項目IDはGitHubのコメントID。

```bash
tl parent feedback periods
tl parent feedback list
tl parent feedback list --issue 1200
tl parent --parent 1216 feedback add --snapshot SNAPSHOT --spec -
tl parent --parent 1217 feedback empathize --issue 1200 --item 3456 --spec -
tl parent --parent 1218 feedback take --issue 1200 --items 3456,7890
```

- `periods` はopen/closedを含め、期間・状態・項目数を返す。`list` は共感数の降順で、同数なら項目ID順。共感数は登録した親を除く異なる親の数で、`empathies` に共感の根拠とコメントURL、`observed_parents` に登録した親を含む観測者、`taken_by` に全取り組み先を記す。
- `add` のJSONは `summary`（1行）、`area`、`observation`、`evidence`、`impact` と任意の `proposal`。領域は `skill` / `parent-cli` / `board` / `dispatcher` / `workers` / `review` / `memory` / `other`。根拠は公開可能なURL、PR、ログなどの参照を1件以上含む文字列配列。現在期間の `list` が返す最新の `snapshot` が必要。期間のIssueがまだなければ `list` は空の一覧とsnapshotを返し、`add` がその期間を作成できる。
- `empathize` のJSONは `evidence` と `note`。投稿済みの親からの共感や自己共感は、記録済みのコメントURL付きで拒否する。追加と共感は現在期間のopenなIssueに限る。
- `take` は選んだ項目を担当中の `issue:parent` へ結び付ける。open/closedどちらにも書き込める。別の親による取り組み先も保持する。

書き込みは担当中のセッションと `--parent` を照合する。タイマーと親CLIはリポジトリごとの操作ロック、Issue作成receipt、コメント投稿の試行と確認結果を `${XDG_STATE_HOME:-~/.local/state}/tennis-lab-agents/parent-feedback/` で共有する。
イベントコメントのマーカーには、POST前に記録した一意の `nonce` が付く。投稿応答を失った場合は、認証アカウントのコメント一覧に同じマーカーが見つかった時点でコメントIDを確定する。
`list` は照合を待っている `pending_comment_nonce` と、一覧にまだ現れない `pending_comment_ids` を返す。どちらかが残る間は、そのIssueへの追記・共感・取り組み先の記録を保留し、`snapshot` は `null` になる。
書き込みごとにコメントから本文の一覧を再生成する。本文はUTF-8で48,000バイトを上限とし、共感数順に掲載できる項目を載せる。残りの件数と全項目を読むコマンドを本文に示す。

```bash
tl parent --repo Motoki0705/tennis-lab feedback-rotate --dry-run
```

`feedback-rotate` は期限を過ぎたopenの集約Issueを `completed` で閉じ、現在期間のIssueがなければ生成する。現在期間のIssueがclosedでも再作成しない。同一期間の重複はエラー。未処理項目は元のIssueに残る。
コメント取得、本文更新、終了通知の失敗時も状態PATCHを試みる。終了通知は投稿を記録して再実行時の重複を防ぐ。`closed` / `created` / `skipped` に結果、`errors` に操作の失敗を返す。`errors` があれば終了値は2になる。
`periods`・`list`・`feedback-rotate` は発行元や期間マーカーの不備を `problems` に出す。期間を確定できない正規Issueがある場合、確定済みの期限切れIssueは閉じる。現在期間の一意性を確認できるまで、作成・追記・共感を保留し、現在期間の `list` の `snapshot` は `null` になる。
`--dry-run` では `would_close` / `would_create` を確認できる。`--now` はUTCオフセット付きのISO 8601で指定する。
作成時は固定の期間マーカーとローカルのreceiptを照合する。作成結果が不明なときは、GitHubのIssueとreceiptを照合してから続ける。

導入時は [ラベル同期](../issues/README.md#ラベル)で `parent-feedback` を用意し、[ops control](../ops_control/README.md) の `parent-feedback` を導入・有効化する。
日常の追記は[親セッションのフィードバック手順](../../skills/parent-session/references/feedback.md)、記録済み項目への取り組みは [parent-feedbackスキル](../../skills/parent-feedback/SKILL.md) を参照する。
