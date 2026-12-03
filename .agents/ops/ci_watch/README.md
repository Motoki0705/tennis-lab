# merge後のmain CIの収集と監視

`collect` は指定した範囲のActionsの事実と分類を調査用に保存する。
`watch` はmainへのpushで起きた失敗を検知し、担当親に届ける。Actionsの操作は読み取り用のGETに限る。

## main push の監視

有効世代にこの変更が入った後、CIを確認済みの最近のmain SHAを観測開始点に指定する。
開始点のSHAも観測に含む。初回の取得を確認してから、人間が運用timerを有効化する。

```bash
tl ci-watch watch --repo Motoki0705/tennis-lab --start-sha <full-main-SHA> --detect-only
tl ci-watch main-status
tl ops install ci-watch
tl ops on ci-watch
```

導入はメインcheckoutで行う。[運用ジョブの制御](../ops_control/README.md#導入と接続エラー)を参照。
timerは2分周期で有効世代の `tl ci-watch watch` を1回実行する。
`--detect-only` は検知と記録を実行し、後続の配送を保留にする。
既定の監視状態は `ci-watch/main/` にあり、調査用の状態と同じ `--state-dir` から参照できる。

- **検知。** `ci.yml`（CI）と `knowledge.yml`（Knowledge library）のmainへのpushを観測する。
  同時点で確かめられる後続attemptがあれば保存する。開始を示すstepがない取消は
  `unknown / cancelled_before_start` として、未実行・待機中も理由付きの未知として保持する。
  Knowledge libraryなどのパス条件でrunがないSHAは `no_push_run_observed` になる。
  ログ欠損時も判明済みの失敗は通知する。取得できなかったジョブと理由はattemptの `log_errors` に残し、別途再取得する。
- **候補PR。** 失敗runが完了した時点で、同じworkflowと対象jobに成功が観測できた直近の先祖SHAを基準にする。
  そのSHAの次から失敗SHAまでfirst-parentを辿り、GitHubで実際のmerge SHAとbaseが一致するPRを記録する。
  成功の観測がない場合は観測開始点からの候補を記録し、`no_prior_success` を付ける。
- **配送。** PRのclose対象と親の担当課題、またはPRのhead branchと割当済みbranchを照合する。
  照合には引継ぎ待ち・解除済み・dispatcher受理前の記録も使う。対応する親を特定したあとで現在の配送資格を確認する。
  親が受理前・引継ぎ待ち・解除済みの場合は理由を保存し、次回の監視でも同じ親を照合する。
  複数の親に対応する候補も保留し、一意になった時点で対象の親へ配送する。独立に一意に決まった候補は先に配送する。
  最初の照合でどの候補も親の記録に対応しないときは、同じrepoの配送資格がある全担当親へ要約を出す。
  通知はテスト・完全SHA・runとattempt・候補を含む。
  ClaudeとCodexは[boardの共通配送](../board/parent_bells.py)で受信経路を照合する。
  `notified` は配送経路による受理を表す。Codexのキューに入った通知も含み、受領は `main-ack` で記録する。
  agy受信待ちと引継ぎで受け取った未受領通知は親の `status` とClaude・agyのhookに表示する。回復済みの通知も対象になる。
  確認した通知は現在の担当セッションから `tl ci-watch main-ack --incident <id> --parent <親番号>` で受領を記録する。
  未受領通知が1つの親に絞れる場合は `--parent` を省略できる。複数の親が該当するときは、受領を保存する前に親番号の指定を求める。
  送信先を親番号・担当sessionのハッシュ・世代・engineで固定し、明示的に未配送だった場合は同じ冪等キーで再試行する。
  新規通知は送信キーとCodexの照合マーカーにrepoと親番号を含める。同じ会話・世代の複数の親にも別々に送れる。
  版の記録がない通知は、旧形式の送信キーと照合マーカーを使って保存済みの配送を再確認する。
  受領キーは通知ID・親番号・当初の担当・世代で照合し、受領した担当世代を添える。
  送信結果が不明なら状態を残し、Codex TUIの一時保留など未送信が確認できた場合は次回の監視で再試行する。
- **回復。** 取得済みの結果をfirst-parent順に再評価する。通常CPU shard間でテストが移動しても、同じテストと
  エラー本文を1つの失敗として追跡する。間の合格が遅れて届いた場合は回復とその後の再発を記録し、既送の通知を引き継ぐ。
  後続SHAの合格は、通常CPU shardとSystem dependency testsの計測artifact `results.json`、
  PostgreSQLの既存の詳細ログ、Knowledge libraryのpytest要約から確認する。
  収集エラーは後続SHAで同じファイルの収集を確認すると回復を記録する。
  テストを特定できない失敗は、同名jobと対象stepの成功、またはworkflow単位の成功を根拠にする。
  取消・skip・同SHAの再試行は個別テストの合格証拠に入れない。

状態は `tl ci-watch main-status --sha <full-SHA>` または
`tl ci-watch main-status --incident <id>` で確認できる。
`first_seen_at` は失敗を収集したチェック時刻、`notification_at` は候補を含めて通知を保存した時刻。
`recovery.completed_at` は回復の根拠となったActions attemptの更新時刻、`recorded_at` はその保存時刻。
APIの失敗は `last_poll.errors`、回復証拠の取得エラーは `recovery_evidence_errors` で確認する。
未配送と未受領は `pending_delivery` とincidentの `delivery` に表示される。
保存済み宛先の親番号が欠損・不正の場合は `parent: null` と表示する。
原本を読むには `--state-dir` に監視状態の `main/` を指定して `evidence` を実行する。

定期取得はmainのrefと両workflowのrun一覧を起点とし、ETagを次回起動でも再利用する。
run一覧ではUTCの前日以降を先に取得し、未収集の過去分は1日ずつ取得する。
取得できなかったログや未完了のrunはそのIDで再取得する。完了済みattempt・commit・ログ原本は保存済みのものを使う。
回復証拠は該当するjobだけを取得し、照合した結果を再利用する。
前日より古い完了runの後日再試行は、調査用 `collect` で確認できる。
レート制限ではGitHubが返す再開時刻を保存する。プロセス横断の取得頻度調整は #2692 を参照。

### 運用開始後の再計測

[#2891のB1再調査](https://github.com/Motoki0705/tennis-lab/issues/2891#issuecomment-7297085196)
と同程度の連続した観測期間をUTCの開始・終了時刻で固定する。

1. `tl ci-watch main-status` を期間の証跡として保存する。実際の失敗1件以上で
   `notification_at - occurrences[0].completed_at` の秒数、run・SHA・候補PR・配送状態を記録する。
2. B1の単位に合わせ、CIのmain push attemptの失敗完了から後続main SHAのCI成功完了までを区間とする。
   開始前取消やrunなしのSHAを区間内の未知として残し、重なる区間は併合して件数と秒数を集計する。
   観測終了時に未回復の区間はそこで打ち切った件数と長さも記録する。個別テストの回復は
   incidentの `recovery` で別に照合できる。
3. 期間中のCIのPR runを取得する。たとえば次の一覧から失敗を絞り込み、runの各attemptのjobと失敗ログを
   確認する。mainと一致するpytest nodeと失敗を示し、PRのtest mergeのbaseが当該変更を含むことをGitの祖先関係で照合する。
   `(run_id, attempt)` 単位で数え、同じattemptで複数テストが落ちても1件とする。
   ログやbaseが取得できない場合は照合不能の件数を添える。

```bash
gh api --method GET --paginate \
  'repos/Motoki0705/tennis-lab/actions/workflows/ci.yml/runs?event=pull_request&created=<UTC-start>..<UTC-end>&per_page=100'
gh api --method GET --paginate \
  'repos/Motoki0705/tennis-lab/actions/runs/<run-id>/attempts/<attempt>/jobs?per_page=100'
gh api --method GET 'repos/Motoki0705/tennis-lab/actions/jobs/<job-id>/logs'
```

## 手動収集

```bash
# 初回: 観測開始のmain SHAを明示する（このSHAを含む）。省略するとエラー。
tl ci-watch collect \
  --repo Motoki0705/tennis-lab --start-sha <full-main-SHA>

# 2回目以降: 新しいSHAの発見と、既存SHAのrun/attempt/jobの更新を1回行う。
tl ci-watch collect --repo Motoki0705/tennis-lab

# workflow追加は初回に指定する。既定はci.yml。ファイル名だけ、複数指定可能。
tl ci-watch --state-dir <別の状態ディレクトリ> \
  collect --repo Motoki0705/tennis-lab --start-sha <full-main-SHA> \
  --workflow ci.yml --workflow cuda.yml
```

既定の状態先は `${XDG_STATE_HOME:-~/.local/state}/tennis-lab-agents/ci-watch/`。
`--state-dir` はサブコマンドの前に置く。checkoutに依存しないローカル状態を使い、
同じ状態への収集は `collect.lock` で排他する。競合した起動は待たず非ゼロ終了する。
repository・workflow集合・開始SHA・schema versionの不一致やSQLite破損はエラーで止まり、
既存状態を作り直さない。観測範囲/設定を変える場合は明示的に別の状態先を使う。
GitHub CLIの認証は呼出し側で準備する。対象hostはgithub.comに固定。

`collect` はJSONを返す。`complete` は必要な結果の取得が完了したことを表し、CI成功を意味しない。
CIの失敗自体では終了コードを1にしない。未実行/進行中も終了コード0で `complete: false` と
`pending` のSHA一覧を返す。API失敗・JSON不正・件数不一致・権限不足は終了コード1で `errors` に
endpointと理由を記録する。中断後は同じ引数で再開できる。

## SHAと取得の境界

- 毎回 `refs/heads/main` をGETで固定し、first-parentを前回の発見cursorまで辿る。
  初回は指定の開始SHAまで辿る。mergeの他方のparentや、PRの途中commitは対象にしない。
  SHAの順序は日時に依存しない。cursorが祖先に見つからなければ履歴の書換え等として止める。
- 新しい連続SHAの登録と各SHAの `not_collected` 記録は同じtransactionで保存する。
  cursorは発見位置であり、成功済みCIの位置ではない。取得前の中断でも未取得SHAが残る。
  祖先探索途中の失敗ではcursorを進めず、SHA未特定の失敗も `collection` 記録に残す。
- 各SHAについて指定workflowのrun一覧を100件ずつ取得し、`total_count` と重複IDを照合する。
  件数変動、途中ページの欠落、workflow run検索の1000件上限への到達は取得失敗にする。
  `main` の `push` / `workflow_dispatch` / `schedule` の既存runを観測し、PR用runは除く。
- 各runの全attemptと、それぞれのjobの全ページを取得する。SHA・run・attempt・workflow・jobの
  所属を照合する。同名jobが同じattemptに複数ある場合は再試行の対応が曖昧なためエラーにする。
  失敗jobのログもGETで取得する。ログ期限切れ等も未取得として記録し、原因を推測しない。
- 完了済みSHAも毎回照会する。古いSHAの遅延runや、人間による後日の再試行を期限で切り捨てない。
  取得済みの完了jobログはローカル原本を検査して再利用し、API失敗を挟んでも保持する。
  API呼出し回数は履歴に比例するため、初回に必要な開始SHAを指定する。

## 保存形式と後続からの取得

`observations.sqlite3` に設定、重複のないSHAの連鎖、最後に取得した事実、追記式のイベントを保存する。
最後に検査した時刻と内容の変わった時刻を区別する。同じ事実・分類の再収集では観測イベントを重複追加しない。
再試行、取得失敗からの復帰、後続SHAによる分類の変化は新しい版として追記し、過去の版を保持する。
APIレスポンスとログのUTF-8テキスト原本は `objects/<object ID>` に保存し、内容からIDを計算する。
原本の読み出し時は内容を再検査する。欠落・改変はエラーになり、自動復元しない。

後続はSQLiteへの直接書込みをせず、次のローカル読み取りを使う。いずれもGitHubへのアクセスはない。

```bash
# 追記記録をsequence順に範囲取得。next_afterを次の--afterに使う（境界はexclusive）。
tl ci-watch records --after 0 --limit 100
# 特定SHAの履歴/現在の版
tl ci-watch records --sha <full-SHA> --limit 10
tl ci-watch show --sha <full-SHA>
# 原本参照のobjectから必要な行だけを取得。start-lineは1始まり。
tl ci-watch evidence --object <object-ID> \
  --start-line 1 --limit 100
```

`records` の返却は `schema_version: 1`、`config`、`records[]`、`next_after`、`has_more`。
`--limit` は1〜1000。各記録は次の形で、`kind` は `observation` または `collection`。

| フィールド | 内容 |
|---|---|
| `sequence` | 状態内の単調増加ID。後続が処理済みcursorとして使う |
| `kind`, `sha`, `observed_at` | 記録種別、対象SHA（collectionはnull）、版の保存時刻（UTC） |
| `observation` | SHAの観測内容、またはcollection全体の状態/取得エラー |

`observation` のSHA観測内容:

| フィールド | 内容 |
|---|---|
| `sha`, `parent_sha`, `url`, `committed_at`, `source` | first-parent上のcommitとGET原本参照 |
| `status` | `not_collected` / `pending` / `fetch_error` / `complete` |
| `result` | 未完了/取得失敗はnull、全対象の最新attemptが成功なら `success`、それ以外は `non_success` |
| `workflows[]` | `workflow`、`status`（`not_collected` / `no_run` / `incomplete` / `fetch_error` / `complete`）、`sources`、`runs`、`failures`、`errors` |
| `workflows[].runs[]` | `run_id`、`attempt`、`event`、`status`、`conclusion`、`url`、`source`、`job_sources`、`jobs`。過去attemptも含む |
| `runs[].jobs[]` | `id`、matrixを含む`name`、`status`、`conclusion`、`url`、`source`、`steps`、`log`（未取得はnull）、`failures` |
| `errors[]` | 取得失敗の `endpoint` と `reason`。既知の結果を併記してもSHA全体は成功にしない |
| `failures[]` | 全workflow/attemptの失敗発生と分類（下記）。同じ署名の別発生を保持 |

原本参照は `endpoint` と `object`。ログ未取得の参照はendpointだけで、取得失敗の理由は `errors` にある。
`show` は最新の観測版に加え `sequence`、`observed_at`、`checked_at`（最後のSHA取得時刻）を返す。
未取得の `checked_at` はnull。存在しないSHA/原本を「対象なし」の成功に変換しない。
`collection` はhead/cursor/取得件数/未完了SHA/エラーの全体状態を記録する。
祖先取得失敗では既存SHAの結果を消さないため、後続はSHA観測と併せてcollectionのエラーも確認する。
一時失敗から復帰した収集もcollectionの新しい版になり、未解消の取得障害と区別できる。

## 失敗署名と分類

署名のversionは `ci-failure-v1`。workflowファイル名、matrixを含むjob名、失敗したpytest node ID、
エラー要約から作る。ログの時刻/ANSI、メモリアドレス、Pythonの行番号は正規化する。
pytestの短いsummaryがあればテスト単位、それ以外はjob単位にする。
同一署名の発生IDは `(sha, run_id, attempt, job_id, signature)`。
後続 #1452 は署名で照合し、発生IDとsequenceで二重処理を防げる。issueへの書込みはこのCLIでは行わない。

各失敗は `signature`、`workflow`、`job`、`test_id`、`error`、`failed_steps`、`sha`、`run_id`、
`attempt`、`job_id`、`job_url`、`job_conclusion`、`evidence`、`infrastructure_evidence`、`classification` を持つ。
根拠には原本参照・1始まりのログ行番号・抜粋がある。行番号nullはjobの結果から生成した要約であり、
ログを取得した証拠ではない。対応する失敗jobがないrun失敗はjob名 `<workflow>`、job ID nullとして残す。

| `classification.category` | 判定根拠 | 確信度 |
|---|---|---|
| `runner_infrastructure` | 明示的なrunner通信/停止エラー、または失敗した依存取得/設定stepと通信/容量エラーの併存 | high |
| `flaky` | 同SHA・同runの後のattemptで同名jobがsuccess。skipped/neutralや別runのsuccessは使わない | medium |
| `code_regression` | 隣接するmain SHAで、同じテスト/具体的なコードエラーの署名が継続 | medium |
| `unclassified` | 不足・未知・一般的なexit codeだけ等 | low |

`classification` は `confidence`、`assessment: hypothesis`、`reasons[]` を持ち、
規則名と根拠のSHA/run/attempt/job/原本を残す。明示的な基盤エラー、同SHAの再試行成功の順に優先する。
テストjob内の一般的なnetwork例外だけでは基盤障害にしない。run欠落のSHAを飛び越して継続失敗と判定しない。
隣接SHAの同じ失敗に再試行成功の反証がある場合も、回帰と決めず分類不能として反証を残す。
同じjobの成功は個別テストの実行や外部状態の一致を証明しないため、flakyと回帰は確定原因にしない。
分類不能を空配列や成功に読み替えない。回復の確定や関連変更の調査は後続へ渡す。

## 検証

`test_ci_watch.py` は調査用収集の連続SHA、ページ境界、中断と再開、原本と失敗分類を検証する。
`test_main_ci_watch.py` はfake Actions・一時状態・fake receiverで、監視の候補・配送・回復を検証する。

```bash
.venv/bin/python -m pytest -n 2 -q tests/e2e/agents_ops/test_{ci_watch,main_ci_watch}.py
```
