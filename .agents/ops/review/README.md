# 正式レビューとマージの自動進行

親の判断は [レビューと受入](../../skills/parent-session/SKILL.md#レビューと受入)、現在の操作と入力は親CLIの応答とヘルプを参照する。

## 実行と保存

- [merge_gate_impl.py](merge_gate_impl.py) はrepoとPR番号で予約を照合する。親の明示要求でcontrollerが起動し、親stateの `progressions/<run ID>/state.json` に対象HEAD・指摘・修正・通知を永続化する。
- [parent_review_impl.py](parent_review_impl.py) は起動意図を保存してread-only reviewerを呼ぶ。同じrunに保存された出力は、対象・指示・runnerの終了・回収を照合して採用する。PRコメントには保存結果の表示用コピーを投稿する。横断指摘の `prs` はレビュー対象内のPRを示す。対象外の番号は重複を除いて `related_prs` に保存し、対象PRへのコメントで参照を表示する。
- [progression.py](progression.py) がマージ前検証、依存待ち、コンフリクト等の修正、マージ後確認を進める。[progression_backend.py](progression_backend.py) が権限、現在のHEAD、GitHub上の状態を照合する。完了判定はmerge commitと対象Issueの終了で行う。
- [knowledge_records.py](knowledge_records.py) は差分スコープの確認とローカル検証（`kg_validate.py --check-summary --base-ref <base>` と `kg_repro_paths.py`）を行い、GitHubが認識する閉鎖対象を確認する。[knowledge_evidence.py](knowledge_evidence.py) が現HEADの受入確認とPR本文を照合し、[knowledge_progression.py](knowledge_progression.py) が専用マージ要求を保存する。
- workerログ・判断ログの公開はそれぞれの専用経路を使う。[worker_logs](../worker_logs/README.md)・[decision_logs](../decision_logs/README.ja.md)

`review-inspect` は各PRの `draft`（不明なら `null`）と、`review_candidates` の対象外になった理由を `excluded_reason` に返す。理由は `not_open`、`draft`、`draft_status_unknown`、`records_only`、`inspection_error`。取得に失敗した場合の詳細は各PRの `errors` を参照する。

通常の起動では、毎回異なるIDで `tennis-lab-merge-gate-<launch ID>` systemd user serviceを作る。起動元の固定HEADから
`<state_dir>/merge-gate-checkouts/<launch ID>` に運用コードとqueue読取用モジュールを展開し、共有 `.venv` をリンクする。
運用コードに未コミット変更があれば起動を拒否する。serviceは準備完了を通知してから進行を開始し、停止後に専用worktreeを回収する。
controllerと標準review runnerは固定した版を使い、保存済みの `checkout` でGit照会・fetch・レビュー用worktree作成を行う。
`git-sync` と共有するlockはレジストリ処理の区間で取得する。

起動の失敗は `controller_start_failed` として進行に記録する。CLIのエラーと `controller.log` に原因が残る。
稼働中のcontrollerからの結果は [親CLIの受領](../parent/README.md#ワーカーの起動と受領) に届く。

メインcheckoutから `merge_gate.py --state` を直接実行した場合は、同じcheckoutの版を保護する。
観測間隔で版が変わると中断を `parent_wait` に記録して75を返し、新しいCLIが通知を配送する。
この進行を再開する際、マージ後確認の段階に保存されたmerge commitは引き続き照合する。

`review_capacity_deferred` で中断した場合は、容量回復後に `merge-continue` で同じレビュー回を再試行できる。
レビューCLI未起動の証拠とランナーの終了を照合したときに起動枠が戻る。各試行の記録は
`review_usage` で確認できる。`repair_capacity_deferred` も、同じ修正IDで再試行するための中断になる。

レビュー資料の取得範囲は [review_tools](../lib/review_tools/README.md)、過去事例での検証は [比較harness](evaluation/README.ja.md) を参照。

## 正式レビュー結果

[結果schema](result_schema.json) は `summary`、`blockers`、`minors`、`unchecked` を受け付ける。指摘の重大度と根拠の定義は [レビュアーへの指示](finding_instructions.md) に置く。各指摘は対象PRを `prs` に持ち、対象外PRは保存時に `related_prs` へ移す。blockerには `trigger` と `failure` が必須で、PRコメントと作成ワーカーへの指摘に含める。minorは最大3件。未確認事項は理由付きのテキストで保存する。

```json
{
  "summary": "未検証の変更が受理される経路がある。",
  "blockers": [
    {
      "prs": [1250],
      "title": "以前の検証結果で変更後の版を受理できる",
      "trigger": "検証後にPRを更新し、対象HEADを付け替えて受入を実行する。追加の障害や競合は不要。",
      "failure": "旧HEADの検証を使って成功を返す。未検証であることは表示されず、利用者は受入後に照合をやり直す必要がある。",
      "detail": "例の completion.py:84 は保存した検証結果の有無だけを調べ、現在のHEADと比較していない。"
    }
  ],
  "minors": [],
  "unchecked": []
}
```

結果をPRに記録し、blockerがあれば対象PRごとの自動修正に進む。PRコメントには指摘と未確認事項が見出し付きで載る。minorへの対応は任意とする。

コントローラーの再開時は、保存済み結果を使って認証済みの投稿者とコメント本文を照合し、未投稿分を送る。GitHubの一時障害では同じ結果の投稿を自動で再試行する。minorのみの結果で、公開可能なコメントの投稿が再試行後も失敗した場合は、投稿先を示してマージ前に停止する。私的情報など公開の検査に通らなかった本文はローカルに保存し、`publication_warning` を記録する。

保管中の旧レビュー結果は読み取り時に停止指摘を `blockers` に移し、明示続行の記録を `blocker_continuation` に引き継ぐ。対応待ちの指摘は未対応のまま `parent_wait`（再開先 `blocker_wait`）として読む。完了・移管済みのPRでは指摘と対応を履歴として参照できる。照会では保管ファイルを書き換えない。旧runnerのfinalは、完了と保存schemaを照合して回収する。

## マージ用の証拠と送信

記録専用マージは、対象比較（`base` / `head` / `merge`）に対してローカルで `kg_validate.py` と `kg_repro_paths.py` を実行して検証する。参照リンクとコード関係のパスは、疎チェックアウトで省かれたファイルも含め、`--reference-tree <merge>` で検証対象コミットのツリーから照会する。検証済みbaseと現在のPR比較のbaseがともに `main` の祖先なら、その後の `main` の変更内容によらず検証済み結果を使ってマージできる。コンフリクトがある場合、ローカル検証が失敗した場合、または祖先関係を確認できない場合は `parent_wait` に移る。マージ送信前なら、修正または `main` を取り込み、新HEADの実行証拠を更新して `merge-continue` する。

`merge-knowledge` で追加する親番号の停止照合は、正式な子Issueがあり、分割前の自作業が停止済み・全担当終了済み・採用結果なしの場合に省く。親本文の「作業状況・停止事項」に残る停止マーカーも、この自作業の記録として扱う。

同じ親レジストリを使うcontrollerのマージ送信はリポジトリ単位で排他し、送信直前に `main` のtipと検証済みbaseを再照合する。同期マージAPIでPRのHEADを固定し、マージコミットの第2親をそのHEADと照合する。第1親が送信時のtipから変わった場合は、検証済みbaseが第1親の祖先であることを照合し、条件を外れたマージは受入保留にする。 [GitHubの同期マージAPI](https://docs.github.com/en/rest/pulls/pulls#merge-a-pull-request)

記録専用マージでは、比較とローカル検証の完了後に親操作ロックを取り、担当・実行根拠・停止を最終確認してから送信する。送信意図の保存から同期 API の応答までは、同じ親の `agree` と `basis-revoke` と直列になる。

## マージ前検証とmainの前進

- PR CIは使用しない。正式レビューが完了し、すべてのblockerの対応が確定したら、PR形状（open・ready・競合なし・branch/base/closing一致）・人間制御・先行依存を確認してそのHEADを指定してマージする。自動マージは人間が有効にした `AGENT_AUTO_MERGE=1` のもとで行い、`needs-human` や停止指定が残る対象を保留する。コンフリクトがなければ `main` の前進で取り込みをやり直さない。
- コンフリクトやPR形状エラーがある場合は作成ワーカーの自動修正へ進み、push後は新HEADのマージ前検証（`gate_wait`）へ戻る。
- マージ後はmerge commitと対象Issueの `closed/completed` を確認して完了にする。

### CI撤去前に保存した進行

候補世代の検査・`merge-status`・`merge-continue` は、通常レビューと記録専用マージのバージョン1の保存済みstateを次の規則で読む。

| 保存済みの対象 | 読み取り後の対象 |
|---|---|
| `stage: ci_wait` | `stage: gate_wait` |
| `stage: parent_wait`、`resume_stage: ci_wait` | `stage: parent_wait`、`resume_stage: gate_wait` |

`merge-status` の各PRの `stage_migration` に、変換した `field` と `from`・`to` を表示する。読み取りはメモリ上で行い、次の通常のstate保存で変換結果と変換記録を書き込む。保存済みのCI観測・待機理由は履歴として参照できる。担当親が `merge-continue` すると、現行の権限・PR状態・依存の照合に従う。すでに進行外でマージした通常PRは親待ちとなり、担当親が `merge-confirm --prs` でマージ後確認を行う。

クローズ対象Issueを持たない記録専用PRも、同じ親に保存された親待ちの記録専用runと対応すれば `merge-confirm --prs` で後確認できる。保存済みのHEAD・受入証拠・実装PRとの関係を現PRと照合し、マージコミットの両親・`main` 上の来歴・記録専用の差分を確認する。元のrunの対象を `transferred` にして、確認runにマージ結果と関連Issueの状態を保存する。

進行readerや候補のstate検査を変更すると、push前の規約テストで保存済み段階の読み取りを確認する。

## 記録専用PRの実行証拠

独立した実験・文献の記録と、それを再現する同梱スクリプトを記録専用PRにまとめる。実装・検査器・スキーマ・運用設定の変更は通常PRで扱う。記録だけでIssueの受入条件を満たすときは `Closes #<issue>`、実装に付随する記録は `Refs #<issue>, #<実装PR>` を使う。PR本文に閉鎖対象を明記する。

[検査器](knowledge_evidence.py) は `## 実行証拠` の本文を1つの `json` コードブロックとして読み、PRの完全HEADと照合する。補足は別の節に書く。実行が受入条件にあるか、再現スクリプトに変更がある場合は、その版でのコマンド、終了値、観測した結果を示す。

````markdown
## 実行証拠

```json
{
  "head_sha": "0123456789abcdef0123456789abcdef01234567",
  "status": "passed",
  "command": "bash knowledge/runs/example/repro.sh",
  "exit_code": 0,
  "result": "評価32件が完了し、指定された全出力を生成した。"
}
```

## 実行の補足

評価条件とログの保存先は記録ノードに記載した。
````

実行を伴わない受入では `head_sha` と `"status": "not_required"` を記す。HEADを更新したら実行証拠と親の受入確認を結び直す。親が提出する受入確認の入力は `tl parent merge-knowledge --help` を参照する。

## 自動修正の入力と失敗

- dispatcher の新しい修正登録は、進行 state に同じ run・PR・委任・実行根拠・runner が保存されて初めて有効になる。修正の予約と起動は、この保存済みの紐付けを照合する。
- blockerはレビュー結果の順に `B1`、`B2` と採番し、影響を受ける各PRの作成ワーカーの同じsessionへ対象HEADと一緒に渡す。結び直しでレビュー入力が変わった場合は、指摘IDにラウンドを含める（例 `R2-B1`）。未対応の指摘と親の判断理由を次の修正ターンに引き継ぐ。修正は新しいpush済みHEADと指摘ごとの成功した検証を照合する。異議や受入条件・範囲・合意の変更依頼は `blocker_objection`、作成ワーカー不在・再開不能・報告欠落・上限到達は理由付きの `parent_wait` になる。
- blocker対応はPRとレビュアーの判定ラウンドごとに、作成ワーカーが開始した新規修正を3回まで行う。未起動と検証待ちからの再開は別に数える。起動した修正の報告を回収できなかった場合は修正に含める。検証結果はレビューcontrollerが読み、同じ作成ワーカーへ最大6回渡す。上限の応答は現在の枠と累計を `repair_usage` に記録する。修正の続行は `merge-continue` の `request_fix`、検証待ちの続行は `--instruction-file` で指示できる。親が続行を判断すると履歴を保持したまま回数枠を開く。応答の書式は [修正ターンの指示](../lib/repair_turn.py) にある。
- 修正直送中に親の台帳が競合すると、担当・世代と保存済みの起動証拠を照合し、同じ修正依頼の起動を最大3回再試行する。dispatcherは起動直前の競合でも同じ予約を次の起動周期に戻す。この再試行は修正ターン数に加算しない。競合が続けば `repair_registry_busy` を含む理由で停止する。台帳の更新が落ち着いた後に、受領した案内に沿って `merge-continue` でレビューを続けられる。
- 修正の起動直前に `needs-human` が確認できた場合は起動前に取り消し、直前に実行した作成ワーカーのターンを再開元にする。人間の判断を反映してラベルを解除した後、`merge-continue` でレビューを続けられる。
- コンフリクト・PR形状の修正には停止理由と対象HEADを渡す。この修正にも新規修正3回と検証結果での再開6回の枠を個別に設ける。修正済みのblockerがある場合、後続のblocker修正と競合・PR形状修正にも指摘別の再検証を含める。親が競合を引き取った場合も、更新後のHEADと指摘ごとの検証を全件照合する。証拠が揃うとマージ前検証を進める。すべての自動修正で共通の指示入力上限を適用する。
- `parent_wait` で止まったrunのPRを手動でマージした場合は、`merge-confirm --prs` で後確認できる。止まったrunの対象は確認runへ `transferred` として引き継ぐ。controllerが稼働中のrunと、親待ちでないrunのPRは拒否する。

GitHubで未マージのPRを閉じ、controllerが止まった後は `merge-abandon --run-id RUN --pr 1250 --reason '取り下げ理由'` でそのPRの進行を取り下げる。`merge-status` の対象は `withdrawn` になり、未解決の指摘に `pr_withdrawn` と理由が残る。同じrunのほかのPRは続行できる。受入証拠が取り下げたPRに付いていた場合は、マージ済み成果を確認し、`verify-result --child CHILD --pr MERGED_PR --evidence-file FILE` にその検証を登録する。

## GitHub の再観測

- 通常 PR と記録専用 PR は、`mergeability_unknown` を 5、10、15、30、30、60 秒の間隔で最大6回再観測する。記録専用 PR の最終照合にも同じ上限を使う。再観測後も判定不能なら `mergeability_unknown` で親待ちに入り、`gate_wait` から再開できる。
- GitHub の HTTP 500・502・503・504 と接続障害は、PR・依存・マージ後確認の読み取りとレビュー起動前の照合で 10、20、40、60、60 秒の間隔で最大5回再観測する。正常な観測で回数をリセットし、再観測後も障害が続けばエラーを記録して親へ返す。`merge_pending` と `repair_pending` の過渡エラーは `recovery_required` で親へ返し、保存済みの実行意図を照合する。

## 正式レビューの障害復旧

有効な結果を得たrunの正式レビューは1回で確定する。`review-request` を再送すると既存runを返す。通常の `merge-continue` は元のラウンドを継続し、完了済みのrunner出力から保存結果を回収する。

`merge-rebind` で正式レビューの入力が変わった場合は、旧ラウンドを履歴に残し、同じrun内で新しいラウンドを予約する。再試行の上限は新しい入力の初回起動から数える。

障害時は `merge-continue --run-id RUN --retry-review ROUND --instruction-file recovery.md` で、`merge-status` の `review.round` にある失敗ラウンドを指定する。run単位で明示再試行は最大2回、初回を含めて最大3ラウンド。全対象PRと前回から同じHEAD、現在の担当・世代・実行根拠を照合して、次のラウンドを保存する。同じラウンドへの指示の再送は拒否する。

再試行はworktree作成後に権限とGitHub上のHEADを再照合する。起動意図の保存からランナー起動まで、実行根拠の取消しと同じ親操作ロックで直列化する。

ランナーの終了理由が `runtime_error`、`usage_limit`、`startup_failed` のいずれかで、プロセス終了・回収とレビュー用worktreeの回収を確認できた場合に再試行できる。最初のruntime結果を保存する前の中断も対象となる。ランナーが継承する起動ロックの解放、worktreeとGit登録の回収、AI起動前の初期化で生成されるファイルだけが残っていることを確認する。一時結果が残る場合はrunと指示への一致、ランナー終了とAI未起動も照合する。起動痕跡がある場合や照合できない場合は親待ちを維持する。保存済み結果または完了済みrunner出力があれば通常の `merge-continue` から継続する。PR形状・依存・停止・マージ後確認は通常どおり照合する。

`merge-status` の `review_history` に次のラウンドを予約した時点の失敗理由が残る。`review_usage` では同じラウンド内の容量不足も個別の起動試行として表示し、試行ごとの終了理由とAI起動を確認できた回数を確認できる。

## 手動親への通知

`blocker_objection`、`parent_wait`、`completed`、`publication_warning` は、手動親のローカル担当記録にrunとイベントIDごとに保存する。ClaudeとCodexには、担当と世代が一致する登録済み経路へ [呼び鈴](../board/README.md#呼び鈴の実経路と受信hook) を送る。Claudeとagyのhookは、現在も親の判断を要する未確認通知を親番号付きで表示する。完了と公開警告の履歴は `merge-status --run-id RUN` で確認できる。掲示板の名前が未割当でも進行通知は参照できる。
自律親はdispatcherのwakeを使う。dispatcherの記録を持つ手動引継ぎ先には現在のセッション役割を照合し、手動親の経路へ送る。
固定世代のcontrollerが旧形式のイベントを保存した場合は、保存済みrunのrepo・親番号・担当世代とイベントの一致を確認してhookへ表示する。
引継ぎ前にイベントだけが保存されていた場合も、対象のrunと引継ぎ履歴を照合して受領側に表示する。
配送結果を確定できない旧形式のイベントには `legacy_controller_event` を表示する。

`receive-worker` は保存済みイベントから結果を返し、未受領のものを記録する。`receive-worker --run-id RUN` では、マージ進行中に `blockers_resolved` の対応表を受領できる。`completed` でも対応表とマージ結果を読める。`merge-status` の `blocker_responses` は現在の対応表、`progression_notifications` は呼び鈴の配送状態を返す。受領済み、または続行で処理済みになった通知は `status` の未対応件数から外れる。
