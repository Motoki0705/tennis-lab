# worktreeの期限削除

メインcheckoutの `.claude/worktrees/` 配下にある、このrepoに登録されたworktreeを、
作成から保持期間（168時間＝7日）以上経過した最初の日次実行で削除する。
保持期間は [storage.py](storage.py) の `LIFETIME_HOURS` で設定する。期限は記録済みの作成時刻に
保持期間を加えて実行ごとに求めるため、変更は既存の登録にも適用される。

| 期限後の扱い | 条件 |
|---|---|
| 残す | 未保存の作業がある（下の3種類） |
| 残す | `git worktree lock --reason agent-workflows <path>` の保護ロックがある。使い終えたら `git worktree unlock` で外す |
| 残す | `agent-workflows` の名簿・印にある担当worktree。旧 `lead` の担当が終わるまでの経過措置 |
| 削除せず失敗にする | 未保存の作業の有無や名簿を確認できない。ほかに未保存の作業が見つからず、ignored以外にGitが読めないディレクトリや、repositoryと認識できない内側の `.git` がある場合も含む（Gitはその中の作業を結果に含めない） |
| 削除する | 上のどれにも当たらない。未push/未merge・ignoredのみ・利用中・queue参照・通常のworktree lockは残す理由にしない |

| `unsaved` の値 | 数えるもの | 削除の対象に戻す方法 |
|---|---|---|
| `uncommitted` | 変更・ステージ済み・未追跡のファイル（ignoredを除く）、`assume-unchanged`・`skip-worktree` で隠れうる変更（sparse checkoutを含む）、rebase・mergeが退避した変更 | commitする、flagを外す、rebase・mergeを終える |
| `unreachable_commits` | どのブランチ・タグ・リモートからもたどれないcommit。ディレクトリが無くなった登録でも調べる | ブランチを作る |
| `nested_repository` | 初期化済みのsubmoduleや、gitlinkで記録した内側のrepository。中のcommitはworktreeと一緒に消えるため、内容によらず残す | 内側をpushしてから手動で削除する |

worktreeを消してもブランチは残るので、ブランチ上の未pushのcommitは失われない。
ignoredのディレクトリにあるrepositoryは、ほかのignoredと同じく保護しない。

停止処理の間や隔離の直後に書かれた作業も、登録解除の前に調べ、見つかれば元のパスへ戻して失敗を返す。
この場合、そのworktreeのプロセスとqueueのジョブはすでに停止している。次の実行からは停止も行わず残す。
期限内の編集・commit・利用再開で期限を延長しない。個別承認は不要。

```bash
tl worktree-cleanup scan
tl worktree-cleanup cleanup --dry-run
tl worktree-cleanup cleanup
tl ops install worktree-cleanup
tl ops on worktree-cleanup
tl ops off worktree-cleanup
tl ops run worktree-cleanup
tl ops status worktree-cleanup
tl ops logs worktree-cleanup --lines 100
```

timerは毎日 **04:30 Asia/Tokyo**。`Persistent=true` により停止中に逃した発火を補う。
ON/OFF/status等の契約は [ops_control](../ops_control/README.md)。`agents` 集合には含めない。
service停止は子プロセスを含む。中断された削除は次回cleanupで再開する。
unitの導入・有効化はmerge後のホスト検証で行う。

serviceと手動のspin入口は `tl worktree-cleanup` で起動する（[運用入口の起動](../lib/README.md#運用入口の起動)）。
モジュールの直接実行は終了コード78で拒否する。spinを使わない場合は
`tl worktree-cleanup scan` または `tl worktree-cleanup cleanup [--dry-run]` を起動する。

## 作成時刻と状態

[inventory.py](inventory.py) が `.git/worktrees/<id>` の開いたディレクトリにLinux `statx` を実行し、
birth timeを取得する。既存worktreeも同じ方法で移行する。取得不能のときだけ削除ツールの初観測時刻を
`source=first_observed` として保存する。mtime/ctime・最古commit・reflogは作成日時に使わない。
最初に記録した作成時刻と根拠を維持し、後日のbirth timeの取得可否で作成時刻をリセットしない。

状態は `${XDG_STATE_HOME:-~/.local/state}/tennis-lab-agents/worktree-cleanup/<repo-key>/`。
repo-keyはGit common directoryから算出し、別cloneの状態を分離する。
`worktrees.json` のschema v2にUTCの作成時刻、根拠、管理ディレクトリと実体の
filesystem ID・inode・birth time、管理ディレクトリのUUID、
パス、HEAD、削除phaseをfsync＋atomic renameで保存する。同パスでも管理ディレクトリが別個体なら
新しい記録にする。対象の管理ディレクトリにはwrite-onceの `tennis-lab-expiry-id` をFD相対で
atomicに作り、birth timeが取れずinodeが再利用されてもUUIDの不一致で再作成を識別する。
UUIDは個体の識別だけに使い、作成日時の根拠にはしない。管理ディレクトリと実体のFDを保持し、
gitdirの対応とパスの個体も再照合する。symlink・不正なUUIDは推測で置き換えず失敗とする。
削除の全phaseで記録IDと管理ディレクトリのidentityは保存済みの値を維持する。
読込時と同じ検査を保存前にも行い、保存keyと記録IDの不一致などは既存stateの置き換え前に失敗とする。

filesystem IDは、開いたFDへの `fstatfs` が返すext4のUUID由来 `f_fsid` を使う。
WSLの再起動でblock deviceの並びと `st_dev` が変わっても同じIDで追跡する。
drvfs/9pは複数のWindows volumeへ同じfsidを返す場合があり、安定した個体照合を提供できない。
現在はext4の永続IDを取得できるfilesystemを対象とし、取得失敗・0のID・他のfilesystemは
明示失敗のJSONと非0終了で記録する。実体のbirth timeを確認できない場合も隔離・削除を失敗にする。

[migration.py](migration.py) が旧device形式のactive記録を、管理ディレクトリのinode・保存済みbirth time・既存UUID、
保存パス、管理ディレクトリの `gitdir` と実体の `.git` の双方向登録、実体inodeを照合して移行する。
隔離済みなら保存された `.expired-<id>` の実体を調べる。旧実体にbirth timeが保存されていない形式は、
管理ディレクトリの保存済みbirth timeと双方向登録を根拠に照合し、実体のbirth timeを追加保存する。
移行後も記録ID・隔離パス・作成日時を引き継ぎ、schema v2のstateをatomicに保存してから再開する。
保存の中断では旧stateか新stateのどちらからも再開できる。
隔離実体が残る `stopping`・`quarantined`・`unregistered`・`quarantine_conflict` の削除義務を保持する。
Git登録が消失・再作成されていても、保存された隔離パス・filesystem ID・inode・birth timeと `.git` の旧登録先が
一致すれば実体のidentityを移行し、登録への操作権限を失効させて停止・参照ゲート・FDベース削除を再開する。
旧device番号のfilesystem IDへの対応は、同じstateの記録または保存済み移行前identityと現在の別のGit登録を
管理inode・birth time・UUID・保存パス・双方向登録・実体inodeで照合し、一意に確認できたものを使う。
終了済み記録もこの照合の証拠に使える。旧device番号が現在と同じという理由だけでは対応を確定しない。
実体のbirth timeが未保存の最古形式は、保存済み管理ディレクトリのbirth timeと実体のbirth timeが
ナノ秒単位で一致する場合に限り、その値と保存inodeで個体を照合する。作成日時・期限は変更しない。
照合できない残存は `filesystem_migration.result=blocked` として保持し、cleanup/dry-runは理由付きで失敗する。
隔離実体が消失した旧intentは `superseded` として閉じ、理由・旧identityを残す。
同じ元パスへ作られた新規個体の期限判定は独立して行う。

移行済み記録の再実行は保存されたidentityを使う。旧移行による `superseded` だけは、移行結果が `retired`、
`previous_phase` が上記未完了phase、保存された移行前identityが現記録と等しく、`superseded_at` が
移行の `checked_at` と一致し、隔離実体が残るか検査不能の場合に再解釈する。
元の移行結果を `recovered_retirement` に残してphaseを復元する。成功した再移行は繰り返さない。
`filesystem_migrations` に移行・終了理由と現phase・隔離パスを表示し、終了済みの旧履歴もstateに保持する。
scanで登録消失を観測した記録は再利用せず、同じ管理名・inodeが現れても新しい初観測として扱う。
削除途中の実体の復旧記録は残し、消失した登録への操作権限だけを失効させる。
scan/dry-runは初観測記録・レポートと対象のGit管理UUIDを永続化する。作業内容・Git参照・稼働jobは変更しない。
対象外のworktreeにはUUIDを作らない。UUID導入前でbirth timeも不明な旧記録は再作成と区別できないため、UUID付き個体の初観測から
保持期間を数え、旧inodeだけを根拠に早期削除しない。UUID導入後は欠落scanの有無に依存しない。

`report-latest.json` と標準出力のJSONは、`created_at` / `source` / `deadline` / `decided_at`、
`target`（安全な対象範囲）/ `expired` / `selected`、`discarded_changes` を持つ。
変更にはignored・submodule・隠すindex flagも含む。`unsaved` は上の表の残す理由で、
あれば `protected_by` が `unsaved-work` になる。確認不能ならどちらもnullと理由を示し、期限後は削除せず非0で返す。`results` と追記型 `results.jsonl` はpath・HEAD・判定UTC・
削除成否・エラーを残す。作業ファイルのバックアップは作らない。

`cleanup --dry-run` の `stop_preflight` はrunner記録・training queue・現在のprocessと観測済みPIDを
読み取り、対象run・`reference_gate`（参照と読取不能の診断）を表示する。
既に隔離されていれば隔離パスを、隔離前なら元パスを調べ、`stage=after_quarantine` / `before_quarantine`
で区別する。関係するrunner記録の破損・来歴不明や、関連PIDの参照確認不能は非0で返す。
関連未観測の `uninspectable` だけでは非0にしない。runnerのstatus/stop・signal・停止記録の修復は
行わない。実際の停止・隔離後の参照消失・削除成功はdry-runでは確定できない。

## 停止と再実行

[registry.py](registry.py) は共通名簿 `agent-workflows/leads.sqlite3` の `leads.cwd` を読み取り専用で照合する。共通名簿の保存先が異なる場合にも、Git の管理ディレクトリに `agent-workflows.active` があれば保護する。スキャン後に担当が決まる場合に備え、停止・隔離前にも照合する。名簿への書き込み・解除は行わない。未保存の作業も、削除intentの保存前・停止前・隔離前・登録解除前に確認し直す。

[run_records.py](run_records.py) は研究実行を `logs/*` と対象プロセスの `AGENT_RUNTIME_RUN_DIR` から探し、停止前に対象のcwdを、停止後に終了・回収とrunner/CLI/groupの消滅を確認する。対象を指す記録が既知の研究プロファイルでなければ、runnerへ送らず削除を止める。
state root全体の再帰走査や、workflow自身の `result.json` の読み込みは行わない。
破損したrunner記録は、結果とは別に書かれる `invocation.json` のcwdから対象との関係を分類し、
`stop_diagnostics` に場所・理由・根拠を表示する。対象外と確認できた記録はそのworktreeの削除を止めず、
関係する記録と関係不明の記録は明示失敗にする。processが継承した環境変数だけでrunnerの所属を決めない。

[references.py](references.py) が削除の参照ゲートを実装する。隔離後、同じユーザーのprocessと、
UIDにかかわらず関連を観測したprocessについて、`/proc/<pid>/cwd`・`root`・`exe`・`fd/*`・`maps`
（読めない場合は `map_files`）から隔離パス配下への参照を調べる。fdやmmapだけが残る場合も含む。
`(deleted)` 付きの参照も確認し、パスの共通prefixだけでは別worktreeを巻き込まない。
参照processと観測できた子孫を停止してから再走査する。参照が残る場合や、関連processの参照が
確認不能なら非0で返す。Git登録解除・実体削除の直前にも確認する。既に隔離済みの再実行にも同じゲートを適用する。

関連は、停止準備・隔離前後に対象への参照を観測したPIDとその観測済み親子連鎖、および
runnerとtraining queueの管理記録から求める。
対象への参照を持たず外へchdirした子も、観測済みなら停止を試み、停止失敗を保持する。
観測できず対象の参照もない孤児は削除ゲートに含めない。ホスト全体で孤児の不在を証明する処理は行わない。
別UIDという理由だけで関連PIDを除外せず、停止権限がなければ失敗にする。世代を特定できない管理PIDは
確認不能の分類には使うが、そのPID番号だけでsignalを送らない。

参照を確認できないprocessは `uninspectable` にPID・comm・読めなかった項目・関連の有無を残す。
`stop_preflight.reference_gate` と実行結果の `reference_checks` で確認できる。
同じUIDでもnon-dumpableな常駐processは存在するため、関連を一度も観測していない確認不能processを
一律に失敗にすると、対象と無関係なserviceがすべての期限削除を恒久的に止めてしまう。
この場合は診断だけに留める。**確認不能processが見えない参照を持つ可能性は残る**。
関連未観測のprocessについて、この検出限界を採用する。管理job・観測済みPIDの停止失敗は削除を止める。

[processes.py](processes.py) はPID・boot ID・start ticksと観測した親子関係を保持する。
stat採取後に終了しても、それまでに観測したcwdや親子関係を捨てない。最初からZ/XのPIDは終了済みとして除外する。
同じユーザーで対象を参照するPython/shell等も、Codex/Claudeという名前に限らず停止対象とする。
観測済みidentityはpidfdで固定し、親子をSIGSTOPし、全thread停止後の再観測でも子孫を捕捉してSIGKILLする。
TERM handlerやSIGCONTは実行させず、既知のidentityはreparent後も終了まで確認する。
自分のagent祖先は停止できないため明示失敗し、mainのserviceから再実行する。

停止記録は `native-observed/` のv4 JSONで、観測済みidentityの `tracked` だけを保存する。
停止準備・停止後走査・削除直前の確認で新たに観測した参照元と子孫を、判定より前に耐久保存する。
参照読取後に親が終了しても一致と取得済みの親子辺を残す。観測済み子が参照を失ったり確認不能になっても、
停止義務を次の停止処理と再実行へ引き継ぐ。停止成功が確認されるまで記録を削除しない。
旧 `native-stops/` のv1/v2/v3証拠は上書きせず、妥当な `tracked` だけを読み取って引き継ぐ。
旧baseline・祖先・`unconfirmed`・探索未完了flag・v2の復旧判定は削除ゲートに使わない。
旧証拠が壊れて引き継げない場合は診断に残し、現在の参照確認で判定する。
新しい観測済み停止記録の破損は、既知の停止義務を確認できないため明示失敗にする。
任意の外部daemonや他ユーザーのprocessを制御可能とはみなさない。
training queueは既存のシェル単語decoderで参照を探し、既存cancel CLIを呼び、terminal記録まで照合する。
停止・確認に失敗した場合は非0で返す。失敗は期限延長や恒久免除ではなく、次回も停止・削除を試みる。

[cleanup.py](cleanup.py) は全scan/cleanupを同じflockで排他する。多重起動は終了コード3。
期限到達後の削除intentと元のdirectory identityを先に保存し、実体を同じ `.claude/worktrees/` 内の
`.expired-<id>` へrenameする。移動元leafのFDも保持してrename直後の個体を照合する。
別個体なら停止・登録解除をせず、
NOREPLACEで元へ戻す。復旧先が占有されていれば上書きせず `quarantine_conflict` を残し、
再実行は停止より先に復旧する。rename直後の中断も同じ照合で検出する。
後継を復旧して旧個体の消失が確認されたintentは `superseded` とし、削除成功とは記録しない。
正常に隔離した旧個体は、元のパスからの新規起動を遮断して停止を再確認する。
続いて、開いてidentityを確認した旧Git管理ディレクトリの内容だけをfd相対で削除して登録を解除し、
[隔離した木の削除](#隔離した木の削除)で隔離実体を消す。パスから登録を選び直す `git worktree remove` は使用しない。
管理名が同時に再作成されても新登録に触れないよう、空の旧管理ディレクトリ自体は残す。
空ディレクトリは登録worktreeとして列挙されず、Gitの通常のprune/GCで整理される。
中断後は保存phase・実体identity・現在のGit登録を再照合して不足分だけを行う。
他のmissing worktreeを巻き込む全体pruneはしない。

メインcheckout・対象範囲外のworktree・パス途中のsymlinkは削除しない。
別の登録worktreeを含む祖先の削除と、途中で別個体になったパスも拒否して理由を記録する。
登録worktreeの一番上、またはそこまでの途中のディレクトリに所有者の読みか検索の権限がないと、
登録の一覧を作れず、ほかのworktreeの掃除とレポートの出力も行わずに失敗する。
worktree削除ではbranchを消さない。merge済branchの整理は既存 [cleanup](../cleanup/README.md) の
`apply-auto` をそのまま使う（別timerの次回実行、または明示実行）。

終了コードは0成功、1調査・停止・削除の失敗、2引数エラー、3scan/cleanup同士のlock競合、78は `tl` 外からの起動の拒否。
`--repo` と `--state-dir` は両コマンドに指定できる。時計の差替えはテスト用Python APIでのみ行う。
`--repo` はlauncherのrepoと同じGit共通ディレクトリのcheckoutに限る。別cloneにはそのcloneのlauncherを使う。

### 隔離した木の削除

[removal.py](removal.py) が、開いたディレクトリからの相対操作で1階層ずつ消す。再帰せず、
同時に開くディレクトリの数も深さによらず一定なので、深い木でも失敗しない。

| 木の中にあるもの | 扱い |
|---|---|
| 所有者の読み・書き・検索の権限が欠けた、自分のディレクトリ（tl-runtimeが0o555にした世代のコピーなど） | 開いたまま個体とマウントを照合し、そのディレクトリだけに所有者のrwxを加えて消す |
| ファイル・symlink・ハードリンク | その名前だけを消す。権限は変えず、リンク先（共有 `.venv` 等）もたどらない |
| マウントされたディレクトリ・ファイル | 中身も権限も変えずに失敗にする。`umount` すれば次の実行で消える |
| 途中で別の実体に替わったもの、権限を変えられないもの | 失敗にする |

失敗したworktreeは、残りを `.expired-<id>` に置いたまま `results` の `error` に木の中の場所と理由を書く。
それまでに消した分は戻らない。ほかのworktreeの処理とレポートの出力は続け、次の実行が残りから再開する。

## 検証

```bash
.venv/bin/python -m pytest -n 4 tests/unit/agents_ops/test_worktree_tree_removal.py tests/e2e/agents_ops/test_worktree_removal_mounts.py tests/e2e/agents_ops/test_worktree_cleanup.py tests/e2e/agents_ops/test_worktree_generation_races.py tests/e2e/agents_ops/test_ops_control.py tests/e2e/agents_ops/test_cleanup.py
```

一時repo・worktree、注入時計、隔離registry、fake runner/queue/processを使用する。
ホストのsystemd・実repoの削除は実行しない。
