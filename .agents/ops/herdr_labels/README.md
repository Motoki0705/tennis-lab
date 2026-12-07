# Herdrの親担当表示

Herdr 0.9.5の表示用metadataへ、parent registryの担当を投影する。
通常の呼出し手順は[parent-sessionの担当表示](../../skills/parent-session/references/display.md)。
親AIは[親CLI](../parent/README.md#掲示板と表示の入口)の `parent display <操作>` で呼ぶ。操作名以降の引数は `herdr_labels` パッケージのCLI（`__main__.py`）へそのまま渡り、出力と終了コードも同じになる。
担当・合意・引継ぎの正本は[parent](../parent/README.md)。

## 表示と同期

Agent行は`Alice · 依存作業の確認`のように、セッションの名前と要約を並べる。
名前は[board](../board/README.md#名前とライフサイクル)の有効な割当を読み取り専用で参照する。
名前の未割当は `name_status: unassigned` として返し、要約を表示する。
DBの破損や未知schemaはエラーにし、未割当として隠さない。
`display_agent`は表示名だけを変更し、実際のagent種別と稼働状態には触れない。
source `tennis-parent`で`tl_name` / `tl_parent` / `tl_issue` / `tl_topic` / `tl_engine` / `tl_owner` / `tl_worker_result_label`を管理する。
`tl_name`は有効な名前だけを持ち、未割当では削除する。
`tl_owner`はセッション識別子のSHA-256で、サイドバーには表示しない。
`tl_topic`はセッションの要約。 `tl_parent`は現在activeな担当のキー（`owner/repo#番号`）を空白で区切る。
`tl_issue`は同じ集合の `#番号` をモデル名（`tl_engine`）の右に出す。両トークンともrepo名、数値の親番号の順で全件を並べる。
`handoff_pending`・解除済み・dispatcherの受理前予約は担当番号と未対応結果の対象外。
未読はセッションの受信箱全体を数え、残る担当がactiveなら個別の解除や引継ぎで減らない。
`parent display sync --parent N` は、この担当集合にNが含まれる場合に全件を同期する。
出力は1件なら `parent`、複数なら `parents` にrepoと番号を返す。
旧世代のagyランチャーは `tl_engine` で表示を識別し、管理トークンをキー名で一括削除する。互換期間中はキー名と単一担当時の値を維持する。
`tl_worker_result_label` は全担当の未対応結果の件数と、最も古い結果の子番号・表示更新時点の経過時間を持つ。
対応済みの記録は通知元の親に保存する。同期と結果の対応済み操作で表示を更新し、0件でラベルを削除する。
[結果受領の詳細](../parent/README.md#ワーカーの起動と受領)

### 要約

[`parent summary --text`](../parent/README.md#セッションの要約と担当一覧) が保存した要約を表示する。
表示幅は全角2・半角1で数えて24桁（全角12文字）以内。超過・空・前後の空白・制御文字は拒否する。
単一担当の旧データは、現在の担当と照合できた親ごとの要約を読み取れる。
保存された要約が空のときは `missing_legacy` を返し、名前・担当番号・未読を表示する。
複数担当でセッション記録が欠けるか旧世代の投影値と食い違う場合は、理由付きで同期を保留する。
`parent summary --text` で確認した要約を保存すると復旧できる。

担当の保存後に名前と表示を同期する。片方で障害が発生しても両方を試みる。
`release` / 引継ぎの申し出では、実行したセッションの現在の担当と未読を同期する。
`handoff --accept` では受領側と、前任の表示先として既に確認したpaneの双方を再照合する。
異なる会話が使用中のpaneはその会話に残し、前任にactiveな担当が残っていれば担当・未読を再表示する。
`previous_display_sync` で前任側の同期結果を確認でき、同じ受領操作の再試行でも前任を照合する。
register・handoffの受領時に、担当セッションと確認済みterminalの対応を保存する。
この対応は表示トークンを消しても終了hook後も保持する。
owner記録がない場合は、その会話で担当登録か引継ぎを行う。Claude / Codexでは明示bindも使える。
確認済み記録は、[ClaudeのSessionStart](#claudeのsessionstartによる表示先の移動)または
[agyのstatusLine](#agyの手動起動と表示)が条件付きで移せる。
担当操作が成功して表示だけ失敗したときは終了値1、`parent_action_applied: true`と
`display_sync.status: error`と`display_sync.repair`の修復手順を返す。担当の保存後は表示CLIで修復できる。
Herdr環境・bindのないheadless実行は`not_configured`を返す。
表示CLIでの`not_configured`は終了値1。設定・API・読み戻しの不一致は終了値2。

`.claude/settings.json`のSessionStart/SessionEnd hookは、Claudeが渡す実session_idを用いる。
hookがそのpaneのforeground agentの子孫であることも確認する。
途中に別の同種agentがある場合は子のhookとして拒否し、親の表示を変更しない。
SessionStartは`CLAUDE_ENV_FILE`へ識別子を追記し、担当済みなら表示を復元する。
ただし`source: clear`（Claudeの`/clear`）では表示を解除し、同じsession IDに担当が残っていても復元しない。
`source: compact`（手動・自動のコンテキスト圧縮）は作業の継続なので、Herdrへの同期を行わず
現在の表示・表示先の対応を保持する。親・関連・未登録のいずれも再命名・解除しない。
新しいSessionStartがHerdr内から届いた場合は、そのpaneに残った前セッションの表示も解除・更新する。
通常のsync/clearは別セッションの`tl_owner`を見つけたら拒否する。
終了・引継ぎ待ち・未担当では自分が付けた表示だけを解除する。hookは担当の生死を推測せず、
registryやGitHubを書き換えない。Codexも同じparent CLIとskillを使う。
解除時は`tl_owner`のない初回設定の「関連」「親未登録」も、管理対象の`tl_*`トークンで識別して消す。
管理対象トークンのない別用途の表示名と、他のトークンは保持する。

未読表示の正本と通常の更新は[boardの未読表示](../board/README.md#herdrの未読表示)を参照する。
通常の担当表示syncは`tl_inbox` / `tl_inbox_label`を保持する。
表示解除と別の会話へのSessionStartでは、同じpaneロック内でsource `tennis-board`の
未読トークンも解除し、前の親の未読数を残さない。DBの未読は変更しない。
再開時は名前と担当の表示を復元し、DBの未読数を読み直す。compactでは両方の表示を保持する。

## agyの手動起動と表示

repo rootから手動親を起動する。Herdrの端末から起動すると担当表示も有効になる。
検証対象はAntigravity CLI 1.5.13（Linux）。

```bash
.agents/ops/herdr_labels/agy-parent.sh
.agents/ops/herdr_labels/agy-parent.sh --continue
```

個別再開ではagy自身の `--conversation` または `/resume` を使う。担当登録や変更は起動した会話の
ホスト側 `run_command` からparent CLIで行う。識別の前提は[parent CLI](../parent/README.md#agyの手動親)を参照。

ランチャーは `~/.local/bin/tl herdr-agy-tui` をexecする（hookは `tl herdr-agy-hook`）。`tl` が未導入なら起動前に終了78で止まる。
手動親の `PreInvocation` は、専用のhook設定だけを置いた一時ディレクトリを `--add-dir` で渡して有効にする。
起動した会話だけがこの設定を読み、一時ディレクトリは終了時に削除する。担当登録と引継ぎ受領ではこのランチャーを使う。
未読件数の扱いは[掲示板の仕様](../board/README.md#agyのpreinvocationによる未読提示)を参照。
[Antigravityのカスタマイズ検出](https://antigravity.google/docs/customization-discovery?tab=cli)

Herdr内では一時的な `--settings` で `statusLine` を設定する。他の起動時設定は引き継ぎ、
指定済みのカスタム `statusLine` はその起動中だけ置き換える。Herdrが認識する `agent == "agy"` と
実行元TUIのPID・開始時刻を、`statusLine` と通常同期の両方で対象paneと照合する。
`statusLine` の会話IDとPIDが現在保持する会話ロックが一致したイベントで同期する。
`/clear` や別会話への切替は次の入力前に古い表示を消し、登録済みの会話を再開すれば名前と担当を復元する。
同じ端末に紐付く元のプロセスの終了後は、ランチャーが管理する表示と未読トークンを消す。

別paneへの移動は、新paneのTUIが対象会話のロックを保持しており、登録済みの旧paneが空いたと確認できた場合に限る。
移動前の空き確認と競合時の再照合は[共通のpane確認](#claudeのsessionstartによる表示先の移動)と同じ。
agyではキャッシュされたnative参照より実際の会話ロックで照合する。
表示先は起動した会話のHerdr環境から確認する。表示先の初回登録や修復では、
上のランチャーで担当会話を開き、`parent register` を実行する。

担当が保存済みで表示先の確定を待っている間は、確認済みの会話の `statusLine` に
`parent display destination is unconfirmed` と `parent register` の案内を出す。
終了値0で次の更新を受け付け、表示先の確定は担当会話からの登録で行う。
Herdr接続やboard状態の確認に失敗した場合は、終了値1と原因区分をstderrに返す。
診断にはローカルの会話ID、pane ID、ソケットパスを含めない。

## Codexのclear通知

Codex 0.163.0の標準`SessionStart` hookは、実機では`/clear`直後ではなく次の入力時に実行される。
共通daemonで動く場合はHerdrの端末環境も継承しないため、このhookを表示解除には使わない。
同版へ適用する[TUI側のパッチ](codex-0.163.0-terminal-clear.patch)を同梱する。
`/clear` で新しい会話に切り替えたときと、`/resume` または起動時に同じ会話を再開したときに、次の入力前に端末側が通知する。
clearに失敗した場合、`/compact`、自動圧縮、単なる画面消去では通知しない。

起動元で`CODEX_TUI_SESSION_CLEAR_COMMAND`へ、メインcheckoutの[codex-terminal-clear](codex-terminal-clear)の絶対パスを指定する。
設定値は単一の実行ファイルで、引数・シェル式・repo由来のhook設定として解釈しない。
このwrapperは `~/.local/bin/tl herdr-codex-terminal-clear` をexecし、有効世代のcallbackを実行する。
通常のCodex hookの承認状態は変更しない。

```bash
CODEX_TUI_SESSION_CLEAR_COMMAND="$HOME/projects/tennis-lab/.agents/ops/herdr_labels/codex-terminal-clear" \
  /absolute/path/to/patched/codex
```

clearの通知はstdinの `{"version":1,"event":"clear","session_id":"新しいroot threadのUUID","previous_session_id":"直前のthreadのUUID"}`。
直前のthreadがないときは `previous_session_id` を省略する。再開時は `event: "resume"` と再開したroot threadのUUIDを渡す。
callbackは継承したHerdr paneとforeground Codexの子孫関係を検証する。
`clear` では直前のthreadの配送を保留してから、表示を解除し、新しい会話の表示先を保存する。配送の保留には表示先の登録を要しない。
旧TUIのペイロードは現在のpane記録で直前のthreadを確認する。判別できない場合、別paneで稼働を確認できた経路を保ち、
未確認のCodex宛て経路を一時保留する。この保留は会話の再開か `parent register` で経路を再確認すると解除できる。
`resume` では再開した担当の名前・全担当・未読を復元し、[保留した掲示板通知](../board/README.md#呼び鈴の実経路と受信hook) の配送を起動する。
Herdr外のcallbackは `not_configured` を返す。

直前のthreadが確認できたclearでは、再開の通知を受けるまで経路を保留する。
clearだけを通知する旧TUIでは、再開後の入力や通常の `parent register` でもこの保留は続く。
保留中の投稿は再開した会話の `tl parent board inbox --unread` で確認し、`tl parent board read <投稿ID>` で読める。
自動配送を再開するには、resumeを通知するパッチ版で会話を開く。
callbackの設定がないCodexは、通常の担当操作・表示同期・受信経路を使う。

callbackの非ゼロ終了・起動失敗・10秒のtimeoutはCodex画面にエラーを表示する。
Python側の直近の失敗理由はprivate stateの`herdr-labels/terminal-clear-error.json`に記録する。
失敗を放置せず接続先・プロセス・設定を確認する。フォーカスや題名による代替先の推測は行わない。

この変更が必要なのはTUIクライアントで、共通daemonの再起動は不要。
起動済みTUIにはバイナリの差し替えだけでは反映されない。稼働中の会話を勝手に終了せず、
新規起動から適用するか、会話を保存して再開するタイミングを人間と決める。
Codexの更新時は、その版のclear経路を再確認してパッチ・実機検証を更新する。

### パッチの再現

Codexの別worktreeを`rust-v0.163.0`から作り、パッチを適用する。
既存のCodex checkoutの変更を上書きしない。Rust toolchainとシステム依存は同版の`docs/install.md`に従う。
このリリースtagはCargoのworkspace versionとlock内のローカルpackage versionが異なるため、
パッチにはこの版表記の正規化も含む。外部依存のversion・checksumは変更しない。
TUIの単体テストでは上流のsnapshotとmock daemonに合わせた開発版の番号を使い、通常ビルドでは `0.163.0` を使う。

```bash
# Codexの専用worktree内
git apply /absolute/path/to/tennis-lab/.agents/ops/herdr_labels/codex-0.163.0-terminal-clear.patch
cd codex-rs
cargo build -p codex-cli --profile dev-small --locked
RUST_MIN_STACK=8388608 cargo test -p codex-tui --profile dev-small --locked -- --test-threads=2
```

TUIの統合テストがCLIを起動するため、先にCLIをビルドする。
入力欄の単体テストは実行環境によらず既定のショートカット表示を使い、WSLの表示は専用テストで検証する。
TUIテストはclear成功・失敗、通知失敗、new/compactでの表示保持、clearとresumeのpayloadを検証する。
実機では共通daemonへ接続した使い捨ての会話で、次の入力前の解除と再開時の復元を確認する。

## 同期時の照合

共通registryで割当索引・担当記録・セッション要約を照合する。準備中に担当や表示の元データが変わったら更新を拒否する。
Herdrの対象はcaller contextか明示bindだけで、フォーカスや作業ディレクトリから選ばない。
更新直前にterminal/agentを照合し、更新後に全表示項目を読み戻す。同じ表示への再送は無変更。
同じサーバー・terminalの同期と起動・終了を専用ロックで直列化する。親registryのロックは使わない。
foreground PID・開始時刻・paneの現在sessionを更新前後に確認し、起動・終了後の古い処理を拒否する。
準備中に表示名や管理対象トークンが変わった場合も拒否する。
トークンにはTTLを付けず、終了・再開のイベントで解除する。定期ポーリングは作らない。

## ClaudeのSessionStartによる表示先の移動

Claudeの`startup` / `resume`で、registryのactiveな担当本人が別の端末へ戻った場合に限り、
確認済みowner記録を新しい端末へ移してから表示を同期する。
`HERDR_ENV=1`、実payloadのsession ID、継承したpaneのforeground agentの子孫検査が必要。
新paneにnative参照`agent_session`がある場合は、呼出し元のClaude sessionとの一致も必須。
フォーカス・題名・作業ディレクトリから移動先を選ばない。

旧記録のscopeと`session list`の稼働サーバーを照合し、そのサーバーのagent一覧から旧terminalを探す。
旧terminalがない、別の会話・プロセスへ置換済み、旧サーバー停止の場合だけ、空いたと判断する。
旧terminalに呼出し元のactiveなpanes記録がありforegroundプロセスのstampが一致する場合、
または旧terminalの`tl_owner`が呼出し元のtokenの場合は、生存中として拒否する。
Herdrの取得失敗・不正応答・曖昧な対応も確認不能として拒否し、空きとはみなさない。
ownerのロック内で旧記録を読み直し、確認時と同じ場合だけ置き換える。同時に別の開始が移動した場合は拒否する。

記録のない初回設定、通常のsync / clear / bind、parent CLIの担当操作には自動移動を適用しない。
`clear` / `compact`とSessionEndの扱いも変えない。
SessionStartの拒否・失敗のうち、`require_native_ancestor()`を通過した後の失敗で、
かつregistryでactiveな担当本人と確認できた場合だけ、
`herdr_label.status: error`と理由をstdoutのJSONへ出し、
会話向けの`hookSpecificOutput.additionalContext`（`hookEventName: SessionStart`）と
人間向けの`systemMessage`で修復手順を案内する。
会話にJSONを届けるため終了値は0とするが、通知内では表示同期の失敗と明示する。
同期処理は子孫検査の通過後、`Guard.native_verified`を確認した失敗だけを
`VerifiedSessionStartError`としてhookへ渡す。hookはこの型だけを通知の候補にする。
検査前のpane・process-infoの取得失敗、`CLAUDE_ENV_FILE`への書込み失敗、
子孫検査そのものの失敗はstderrと終了値1で返し、stdoutへ通知を出さない。
Herdr外でbindもないSessionStartは`not_configured`と終了値0を返し、修復案内を付けない。
identity不正・子agent・foreground agentの子孫でない呼出し・入れ子のagent・未担当sessionには
修復案内を送らず、従来どおりstderrと終了値1で拒否する。
registryの読取失敗などで担当を判定できない場合も、担当を推測せず、
判定不能と元の失敗理由をstderrへ出して終了値1で返す。
SessionEndの失敗は従来どおりstderrと終了値1で返す。

## Herdrの表示設定

人間がユーザーのHerdr設定で、既存項目を残してAgent行を次にする。コードは設定ファイルを書き換えない。
編集前に設定を退避し、別のrows_by_agent設定があれば競合を確認する。

```toml
[ui]
sidebar_width = 36

[ui.sidebar.agents]
rows = [
  ["state_icon", "agent"],
  ["$tl_engine", "$tl_issue"],
  ["$tl_inbox_label"],
  ["$tl_worker_result_label"],
]
```

名前と要約は`agent`の表示名に含まれるため、`$tl_name` / `$tl_topic`を重ねて配置しない。
2行目はHerdrが同じ行の値を`·`で区切り、`claude · #2012`のように表示する。
表示解除・担当のないagentでは両方のトークンがなく、2行目ごと消える。
`tl_issue`導入前に同期された表示は、次の担当操作か`parent display sync`で番号が付く。
それまでのboardの改名は表示を更新せず、担当表示の同期を求めるエラーを返す。
Herdrは1つの値を折り返さず、行の幅を超えた分を`…`で切る。既定幅26では要約が入らないので、
幅36を使う。サイドバーをドラッグで狭めると要約の末尾が切れる。
未読は専用行にし、0件ではラベルがなく行も消える。
メタデータのないagentは標準のagent名を表示する。親未登録を親として表示しない。
Space一覧と状態表示は既存設定を使う。
`herdr config check`で検証し、`herdr server reload-config`で再読込する。
実際のサイドバーへの反映を確認する。別クライアントに反映されない場合は、
UIのメニューにある`reload config`でクライアントのローカル設定も再読込する。
設定の有効化のためにサーバーやagentを停止しない。

## Herdr環境変数が届かない実行基盤

人間から表示設定・修復を任された親が、`herdr session list --json`と対象を明示した
`agent list` / `pane read` / `pane get`で**自分の会話**を確認してから実行する。

```bash
tl parent display bind \
  --herdr-session default --pane <確認したpane_id> --terminal <確認したterminal_id>
tl parent display sync
```

識別子の入力・上書きは不要で、bind対象は実行中の自分のsessionだけ。
bindは表示先のローカル記録であり、担当を割り当てない。
以後はterminal ID、agent種別、foreground PIDと開始時刻を照合する。
通常のsyncはagentが終了・置換されたら拒否し、別paneへ黙って追従しない。
保存先は`${XDG_STATE_HOME:-~/.local/state}/tennis-lab-agents/herdr-labels/`。
`bindings/`がheadless実行の接続先、`owners/`が担当sessionとterminalの対応、`panes/`が表示同期の現在session。
手動で表示先を変える場合は、旧画面の終了・実担当・新しい会話を確認し、該当するbindとowner記録を
退避してからbindを明示実行する。SessionEndによる終了後はSessionStartか確認済みbindで再開する。

今回だけの全セッション移行は通常のself-service CLIと分け、親が確認済みpaneへ表示用APIを使う。
確認済みの親画面のowner対応も初回移行で保存する。関連画面には親の対応を登録しない。
共有session IDで複数画面が開かれている場合、IDの一致だけで全画面を親扱いにしない。
会話で役割を確認し、関連作業は`関連`、担当未登録は`親未登録`と表示する。
自動同期は永続したowner対応を必須とする。別画面での再開は上記のSessionStartの条件で照合し、
生存中の担当と同じsession IDを持つだけの関連画面を親へ自動昇格させない。

## 検証

```bash
.venv/bin/python -m pytest tests/e2e/agents_ops/test_{herdr_labels,agy_parent}.py -n 4 -q
```

公式仕様: [metadata API](https://herdr.dev/docs/cli-reference/#panes)、
[サイドバー](https://herdr.dev/docs/configuration/#sidebar-row-layouts)、
[Claude hooks](https://code.claude.com/docs/en/hooks)。
