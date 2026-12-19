# Local GPU GitHub Actions runner

この構成は、公開リポジトリ `Motoki0705/tennis-lab` のGPUジョブと、対象Issue補足追加用のagyを
WSL2上のself-hosted runnerで実行する。通常のPR CIは引き続きGitHub-hosted runnerで
実行し、ローカルrunnerはリポジトリownerが手動実行したジョブだけを受け付ける。

## GitHubでの1回限りの設定

1. Repository **Settings → Actions → Runners → New self-hosted runner** を開き、
   **Linux / x64** を選択する。表示された `config.sh` コマンド中の
   1時間有効な登録トークンを、次節のインストーラーへ貼り付ける。GitHubが表示する
   download/configコマンド自体は実行しない。
2. **Settings → Environments → New environment** で `local-gpu` を作る。
   Required reviewersへ `Motoki0705` を追加し、Deployment branchesは
   `Selected branches and tags` の `main` のみにする。自分自身で承認できるよう、
   `Prevent self-review` は有効にしない。
3. **Settings → Secrets and variables → Actions → Variables** にrepository variable
   `LOCAL_GPU_ACTIONS_ENABLED=true` を追加する。この変数がない間、GPU jobは
   runnerへ割り当てられずskipされる。
4. **Settings → Actions → General → Workflow permissions** が
   `Read repository contents and packages permissions` であることを確認する。
   2026-08-05時点では、すでにこの設定になっている。

登録トークンはsecretとして保存したり、チャットへ貼り付けたりしない。
GitHubの公式手順でも登録トークンの有効期限は1時間とされている。

## WSLでの1回限りの設定

GitHub画面で登録トークンを表示したまま、リポジトリrootから実行する。

```bash
sudo bash scripts/github_actions/install_self_hosted_runner.sh
```

sudoパスワードの後、別の非表示プロンプトでGitHub登録トークンを求められる。
インストーラーは次を行う。

- sudo/docker権限を持たない `tennis-actions` system userを作る。
- GitHub公式release APIが返すSHA-256 digestを検証してrunnerと`uv`を導入する。
- [ローカルストレージ規約](../../.agents/ops/storage_tier/README.ja.md#checkpoint単位とci-assets)に従い、E:のミラー上の `data/` と `ckpt/` だけをrunner用namespaceへread-only bindする。D:だけの新単位はミラー成功後に見える。
- runnerとtraining queueをsystemd serviceとして有効化する。
- runnerから通常ユーザーのhome、検出したWindowsドライブ（`/mnt/c` など）、
  WSLg mountを見えなくする。WSLのDNSが参照する `/mnt/wsl` は遮断しない。
- queue学習とCUDAテストを `/var/lib/tennis-lab-actions/gpu.lock`
  から導出される2-slot protocolで調停する。CUDA CIは従来どおり
  main lockをexclusiveに取得し、`all`として動作する。
- main、`.gate`、`.slot-0`、`.slot-1`の4つのGPU lockを
  `tennis-actions`専用として作成する。

D:/E:切替時の再導入・sudoコマンド・停止対象と順序は、上記ストレージ規約の正本を参照する。

queue runtimeの配置は `install_queue_bundle.sh` に集約している。履歴helperや
共有Python moduleの追加を既存runnerへ反映するには再インストールが必要。
実行中workerの切替と履歴整理の手順は
[Training Queue skill](../../.agents/skills/training-queue/SKILL.md#filenames-and-automatic-history-retention)
を参照し、worker終了後に更新する。

WSLのsystemd serviceだけではWSL instance自体を維持できないため、Windowsログオン時に
WSLへのhandleを保持するTask Scheduler taskも登録する。

```bash
powershell.exe -NoProfile -ExecutionPolicy Bypass \
  -File "$(wslpath -w scripts/github_actions/register_wsl_keepalive.ps1)"
```

Windowsがsleepまたはshutdownしている間はrunnerもofflineになる。常時受付が必要なら、
Windowsの電源・sleep設定もそれに合わせる。

### 物理Dの容量保護を導入する

CIキューは `/mnt/d` を隔離したまま、[物理D:のwatchdog](../../.agents/ops/d_capacity/README.md) が
`/run/tennis-lab-d-capacity/status.json` に公開した判定を読み取る。判定待ちのジョブはキューに残る。
新版の判定を使うため、キューの配布ファイルとwatchdogの両方を更新する。
更新時は、新規の学習投入を控え、実行中のジョブが完了してからキューサービスを停止する。
更新したメインcheckoutから次を実行する。初回は既存サービスの停止手順を省く。

```bash
sudo systemctl stop tennis-lab-training-queue.service
sudo bash scripts/github_actions/install_self_hosted_runner.sh
spin ops install d-capacity
spin ops on d-capacity
```

インストーラーが `/etc/tmpfiles.d/tennis-lab-d-capacity.conf` を配置し、
メインcheckoutの所有ユーザーが書き込める公開ディレクトリを毎起動時に用意する。
watchdogの状態とjournalは [確認コマンド](../../.agents/ops/d_capacity/README.md#deployment) で照合する。

## 使い方

GitHubの **Actions** タブから次を手動実行する。

- **Local GPU tests**: `target=cuda`（既定）ではDINOを初期化してrepositoryのCUDA extensionsをbuildし、
  CUDA preflightの後、`spin test --all --serial -m cuda` を実行する。学習中なら
  GPU lockを取得できず、明示的に失敗する。rendered alignmentとexported player checkpointの
  opt-inも明示的に有効にする。NHTの公開コマンド・B00の保存済みalignment・playerのcheckpointと
  保存済み予測など、各テストが要求する資産/実行環境の準備が必要。
  `target=local-data` では `test_file=tests/integration/submodules/test_checkpoint_loading.py`
  のように実在する1ファイルを指定する。CPU backend・CUDA不可視・native thread各1で
  `local_data and not cuda` を直列実行し、GPU lockやCUDA buildは使わない。
  両方とも `-p scripts.ci_metrics.require_execution` でskip・収集時skip・0件を失敗にし、
  `.ci-acceptance/` のJUnitと再現出力をartifactへ保存する。owner・variable・environmentの
  制限と信頼されたmain refは両モードで共通。
- **Queue local GPU training**: `name`、正確な学習`command`、任意のIssue番号、
  `resource` (`all`/`half`、既定`all`)を入力する。task固有のコマンドは各task READMEを正とし、isolated checkout内で
  依存関係を再現できる `uv run --locked ...` 形式を使う。

`half`は同じGPU上の論理slot予約であり、MIG分割やVRAM上限ではない。
queueは`CUDA_VISIBLE_DEVICES`を変更しないため、2つの`half` jobが同時にGPU全体を
参照する。各jobが同時実行に収まることを利用者が確認する。

学習Actionのsuccessは「queueへの登録成功」を表す。学習本体は6時間を超えても
systemd queue内で継続し、状態・ログ・run checkoutは次へ保存される。

queue serviceの停止時、systemdはservice cgroupへSIGTERMを送るが、強制timeoutや
SIGKILLではwrapperを打ち切らない。各wrapperはqueueが作成・検証したprivate PGIDを
所有し、15秒のTERM grace後にKILLへescalateして、group不在とleader reapを証明するまで
`state=terminating`のままGPU lockを保持する。in-groupのuninterruptible processで
不在を証明できない場合にserviceとcapacityが安全側で停止中のまま残ることは意図した挙動である。
自己daemon化や`setsid`でqueue PGIDからescapeするhost processはsupport対象外である。

```text
/var/lib/tennis-lab-actions/training-queue/
/var/lib/tennis-lab-actions/runs/<github-run-id>-<attempt>/
```

ローカルでの確認コマンド:

```bash
sudo systemctl status 'actions.runner.*' tennis-lab-training-queue.service
TRAINING_QUEUE_DIR=/var/lib/tennis-lab-actions/training-queue \
  /opt/tennis-lab-actions/bin/training_queue.sh status
```

## agyの導入と疎通

対象Issueの補足追加は `tennis-actions` のGoogleアカウントログインを使う。
固定版の導入とログインはデスクトップで人間が行う。GPU runnerの導入スクリプトとは独立している。
Linux x64のversion・版付きURL・sha256・モデルの正本は
[`agents.conf`](../../.agents/ops/lib/agents.conf) の `AGY_VERSION`, `AGY_URL`,
`AGY_SHA256`, `ISSUE_SUPPLEMENT_AGY_MODEL`。環境変数でこれらを上書きしない。

### 導入とログイン

runnerの導入済みデスクトップで、レビューしたmainのcheckoutから実行する。

```bash
sudo bash scripts/github_actions/install_agy.sh
sudo -u tennis-actions env HOME=/var/lib/tennis-lab-actions/home \
  AGY_CLI_DISABLE_AUTO_UPDATE=true \
  /var/lib/tennis-lab-actions/home/.local/bin/agy
```

導入スクリプトは公式GitHub Releaseの固定assetを取得し、SHA-256が一致してから中の `antigravity` を `agy` として配置する。
所有者は `tennis-actions`、置き先は `/var/lib/tennis-lab-actions/home/.local/bin/agy`。
途中の `~/.local` も `tennis-actions` の所有にする。rootの所有だとjobのuvが `~/.local/share` を作れない。
同じpinと導入記録があり、実行ファイルも改変されていなければ再取得しない。このときも2つのディレクトリの所有者を直す。
検証不一致では新規配置せず、既存の実行ファイルも置き換えない。公式のlatest用 `install.sh` は使わない。

2つ目のコマンドで開いた対話画面で、利用するGoogleアカウントへ直接ログインする。
通常ユーザーのログイン情報、OAuth token、API keyをrunnerへコピーしたり、repository secretに保存したりしない。
runner serviceと同じUnix user・HOMEでログインする。認証が切れたときも、この対話コマンドで再ログインする。
認証の画面と保存の仕組みは[公式のCLI認証手順](https://antigravity.google/docs/install?tab=cli)を参照。

### ログイン後の永続設定の確認

#1599で人間が対話画面を終了してから、runner userの
`/var/lib/tennis-lab-actions/home/.gemini/antigravity-cli/settings.json` をエディタで確認する。
対話CLIが設定を保存し直すため、編集はagyを終了した後に行う。

1. `agentMode` が `auto` / `accept-edits` なら、そのキーを削除するか `"agentMode": "plan"` にする。
2. ログインで保存された `model` は文字列、`trustedWorkspaces` は文字列の配列なら保持できる。
   smokeのcheckoutと使い捨て領域が、trustedなパスやその配下に入らないことを確認する。
3. その他の拒否条件は[共通部品の永続設定検査](../../.agents/ops/lib/README.md#agyの読み取り権限と実機プローブ)に従う。
   `unsafe_user_settings` で止まったらrunnerの設定を確認してから疎通をやり直す。

設定の検査・修正はrunner userのファイルで行う。ログイン情報はコピーせず、設定や認証情報をjob summaryへ貼らない。

### 自動更新と固定版の更新

2026-10-31に[公式のself-updater説明](https://antigravity.google/docs/cli/troubleshooting/#resolve-self-updater-locks-and-failures)で、
`AGY_CLI_DISABLE_AUTO_UPDATE=true` により自動更新を無効化できることを確認した。
取得した固定版の実行ファイルも、実行せずに文字列を調べ、同名の環境変数を含むことを確認した。
上の対話ログイン、疎通workflow、共通部品はすべてこの変数を設定する。
別の端末で手動起動するときも、同じ環境変数を付ける。

共通部品は自動更新の停止だけに頼らず、各headless呼び出しの前後で `--version` を照合する。
版が変わっていたら失敗し、別の版で続行しない。ログイン後に疎通を実行して、この確認も通す。
更新するときは、[公式GitHub Release](https://github.com/google-antigravity/antigravity-cli/releases)の
tagとLinux x64 assetのURL・`digest`（`sha256:`）をrelease APIから取得する。

```bash
gh api repos/google-antigravity/antigravity-cli/releases/tags/1.4.11 \
  --jq '{tag: .tag_name, asset: [.assets[] | select(.name == "agy_cli_linux_x64.tar.gz") | {url: .browser_download_url, digest: .digest}]}'
```

新しい版を採用するときは上のtagを変更し、返されたassetを取得してSHA-256の一致と
tarball内の実行ファイル名を確認してから、同じPRで `agents.conf` を更新する。
merge後に導入コマンドを再実行し、疎通が成功してから補足追加に使う。

### 手動の疎通

ログイン後、repository ownerがGitHubの **Actions → AGY smoke → Run workflow** で **main** を選ぶ。
[`agy-smoke.yml`](../../.github/workflows/agy-smoke.yml) は手動起動だけを受け付け、ownerとmainをjob開始前に確認する。
checkoutのcredentialは永続化せず、GitHub tokenの権限はcontents・issues・pull requestsの読み取りだけにする。
既存の `self-hosted, linux, x64, tennis-lab` runnerを使うため、GPUジョブの実行中やデスクトップの停止中は待機する。

workflowは軽量なjsonschema環境で `agy_smoke.py` から共通部品を呼び、
`.github/ISSUE_TEMPLATE/06_context.md` の `##` 見出しを読み取り、実際のファイルと結果を照合する。
job summaryに観測した版・モデル、usage、CLIの所要時間と版の確認を含む所要時間、
試行/拒否件数と引数を伏せたコマンド形式を出す。失敗時も取得できた件数を残す。
log・prompt・会話ID・認証情報・コマンド全文をartifactへ公開しない。
通常の読み取りも使い捨てworkspaceにテンプレートをコピーして実行する。
非公開の生stream・hook判定・捕捉結果は成功・失敗・timeoutとも
`${XDG_STATE_HOME:-$HOME/.local/state}/tennis-lab-agents/agy-smoke/run-*/` に残し、作業workspaceは片付ける。
認証・モデル・版・構造化出力のいずれかで失敗したら修正して手動でやり直す。
この疎通だけでは補足追加の本体を有効化しない。
最後の `--supplement-contract` 段階は本番schemaと原文保存検査を確認する。
契約の正本は[補足追加README](../../.agents/ops/issue_supplement/README.md#原文保存と構造化出力)を参照する。

続くpermissions probe段階は、使い捨ての作業領域で読み取りの成功と、危険なコマンドの拒否・ファイル不変を確認する。
読み取りの前に許可外の `pwd` をhookで拒否し、その後も読み取りを続けて構造化結果を返すことを必須とする。
同じ段階でworkspace外への `read_file` もhookで拒否する。内側の読み取りと結果返却の続行を確認し、
シェルと `read_file` の全試行をhook記録と照合する。未記録・step/対象の不一致・拒否後の実行形跡は共通の `command_hook_mismatch` で失敗する。
入力形式と照合reasonの正本は[共通部品の契約](../../.agents/ops/lib/README.md#agyの共通呼び出し部品)にある。
形式と判定方法・呼び出し数・上限時間は[共通部品の読み取り権限と実機プローブ](../../.agents/ops/lib/README.md#agyの読み取り権限と実機プローブ)を参照する。
両段階が成功してから実機の疎通成功とし、実行は #1599 で人間が行う。

#1599では、このrepoの `.agents/` とuntrustedな使い捨て領域について、次も確認して記録する。

- headlessがtrustの確認待ちで止まらず、テンプレートとpermissions probeの読み取りを完了すること。
  trustを追加して通すことはせず、拒否やtimeoutがあればそのまま未確認としてリードへ返す。
- untrustedなworkspaceで、この呼び出しが配置したPreToolUse hookが実行され、拒否後も続行すること。
  このhookの実行コードはcontroller側に固定する。その他のhooks・MCP・pluginsを読み込んでいないこと。
  workspaceの設定場所と現状は[共通部品README](../../.agents/ops/lib/README.md#agyの読み取り権限と実機プローブ)を参照し、
  privateな診断logや実行結果で確認する。読み込みの有無が判断できなければ、その点を未確認として残す。
  現在のrepoに設定が無いことだけで、存在する場合の挙動まで検証済みとは扱わない。

共通部品の関数・例外・結果の型と読み取り権限の契約は
[ops lib README](../../.agents/ops/lib/README.md#agyの共通呼び出し部品)を正本とする。
ローカルのテストは本物のagyを起動せず、実行ファイルの偽物と小さなtarballだけを使う。
導入テストでは `install_agy.sh --bin-dir DIR --config-file FILE` で一時ディレクトリと
`file://` の偽tarballを指定できる。明示した置き先には現在の実行者の所有権で置き、sudoを要しない。

## 手動のagyコマンド調査

`agy_command_census.py` は本番のwriter/verifierのprompt・schemaを指定commitから読み、
入力JSONを `pipeline.generate` と同じ方法で連結する調査用CLI。
GitHubへの書き込み・公開・本番の権限変更は行わない。
入力はpipelineのcontext（`repo`, `source_revision`, `issue_number`, `url`, `issue`, `comments`,
`managed_sections`）と同じ形で用意し、verifierでは検査済みの挿入指示を `supplements`、生成本文を `supplemented` に加える。修正turnのfeedbackもcontext側に明示する。

すべての入力・使い捨てclone・生ログ・結果は
`~/.local/state/tennis-lab-agents/manual-runs/1566/agy-census/` に置く。
新規run IDを使う。pilotは最大25回、合意済みのmeasurementは別台帳で最大60回、
共通lockで逐次実行する。
`--agy` には `install_agy.sh --bin-dir` で私用に導入した固定版を指定する。
調査には実モデルの利用枠を消費するため、通常のテストから呼ばない。

```bash
.venv/bin/python scripts/github_actions/agy_command_census.py run \
  --phase measurement --timeout 600 --deny-unlisted --prompt-stdin \
  --id writer-example --source "$PWD" --ref HEAD \
  --agy "$private/bin/agy" --role writer --input-json "$private/inputs/context.json"
.venv/bin/python scripts/github_actions/agy_command_census.py summarize \
  --captures "$private/measurement/runs/writer-example/control/capture.json" \
  --output "$private/forms.json"
```

`private` は上記の非公開領域へ設定しておく。measurementは600秒・明示拒否条件を必須とし、
旧pilotの台帳を変更しない。診断も同じmeasurement台帳へ起動前に記録し、上限へ含める。
入力snapshot・verifier候補と実行順を開始前に固定する。quota・認証エラーでは再試行せず停止する。
完了後、所要時間と300秒以内かを保存し、自分が開始した会話の全command stepと
`reconcile_commands()` で双方向に突き合わせる。生の突き合わせ結果も非公開のまま扱う。
`--prompt-stdin` はOSの引数長上限を避け、同じprompt全文を1件の入力イベントとして渡す。
内容の切り詰め・追加turn・会話の再利用は行わず、利用した転送方法をmetadataへ記録する。
CLI起動前の失敗も予約済み台帳から削除せず、上限に含める。

本番と同じ `readonly_settings()` と `--mode plan` を使い、観測のために
`--output-format stream-json` を使う。本番と共有する [`agy_capture.py`](../../.agents/ops/lib/agy_capture.py) は
`(conversation_id, step_index)` で更新イベントをまとめ、`CommandLine` を加工せず保存する。
streamが長い引数を末尾省略した場合は、同じstepのhook記録と省略前prefixが一致するときだけ
全文を復元し、省略表示と採用元も保存する。任意の不一致やstreamに無いhook stepはエラーにする。
soft denialはlogのstep番号と結合する。`DONE` だけで実行済みとは判定せず、
出力・エラーがない場合は不明とする。構造化出力のschema合否とCLI終了は別に保存する。
コマンドの記述用の正規化は権限判定に使わない。現行grammarの判定は原文に対して行う。
実CLIが正規化等によって別の判定をする可能性があるので、実行結果も別に残す。

この手動CLIは共通APIを直接呼ばず、同じCLI引数を組み立てる。
本番の事前検査と異なり、保存済みの起動modeが `auto` でも、
[セッション限定の `--mode plan` 上書き](https://antigravity.google/docs/cli/reference#configuration-keys-settingsjson)
を明示して実行する。永続の許可規則・trustされた祖先・global hookは受け入れない。
実行後にはrequest-review、plan、版・モデル、永続設定の不変を照合する。
設定ファイルの編集、認証情報のコピー、sandboxや自動承認の有効化は行わない。

`--deny-unlisted` は、本番と共有する [`agy_hook.py`](../../.agents/ops/lib/agy_hook.py) で
現行grammarにない形式をPreToolUse hookで明示拒否する。追加の実行許可は与えない。
旧pilotのsoft denial条件とは別に集計する。
設定だけを使い捨てcloneへ配置して終了時に照合し、実行コードはcontroller側を使う。
stdout、log、入力、metadata、集計はprivateのまま扱い、生データをcommitしない。

## セキュリティ境界

GitHubは、公開リポジトリのself-hosted runnerではforkのPRからホストを侵害されうると
警告している。このためGPU workflowsには`push`、`pull_request`、
`pull_request_target` triggerを置かず、ownerチェック、repository variable、
Environment承認をすべて必須にしている。学習commandへsecretを含めてはならない。

- [GitHub: Adding self-hosted runners](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners)
- [GitHub: Secure use reference](https://docs.github.com/en/actions/reference/security/secure-use)
- [Microsoft: Use systemd to manage Linux services with WSL](https://learn.microsoft.com/en-us/windows/wsl/systemd)

### 許可適用後の手動確認

`agy_allowlist_validation.py --private /private/validation --agy /path/to/agy` は、
事前に固定したprivateな `plan.json` と入力を使う手動の確認controller。
既存censusの `preflight` だけをcontrollerプロセス内のscopeで差し替え、
`run_headless` のsettingsファイル・hook・捕捉・照合と、`pipeline.generate` の
writer・不変条件・verifier・1回だけの修正をそのまま呼ぶ。本番API・workflow・smokeへ
安全装置を緩める引数や環境変数は追加しない。scope終了時に元の関数を戻す。
実効plan/request-reviewとsettingsファイルの整合、永続設定digestの前後一致を各turnで確認し、
未確認のturnは除外して停止する。quota・認証エラーは再試行しない。

診断は最大3 turn、全体は20 turnを排他的な台帳で制限する。読み取り9道具の広い組合せと
保護付きdiff、代表的なshell拒否、workspace外read_fileの拒否後の続行を指定し、
実際のhook判定・完了・exit code・nonce・内外canaryで照合する。
6 pipelineを目標とし、新しいpipelineの最悪4 turnを確保できなければ残りを開始しない。
smokeの29 turnのprobeはここから呼ばず、runnerの実機確認で扱う。

過去の閉じた/合意済みissueを固定入力で再生するため、GitHub adapterはsnapshotのみを返し、
適格性判定と安定待ちは測定対象外にする。本文・コメントとモデル入力は維持し、
最初のwriter入力を固定JSONと比較する。編集履歴はsnapshot用の印であり、公開用handoffに使わない。
`apply`・GitHubへの書き込みは呼ばない。生のprompt・本文・コマンド・log・識別子はprivateに保持し、
公開するのは正規化した形式・件数・判定・時間とする。

固定版の実行ファイルを `--agy` で指定する。版不一致など起動前の問題を修正して
`--resume` する場合も同じ台帳を使い、予約枠を返却しない。quota・認証による停止からの
再開は拒否する。過去の完了と停止理由はprivateな再開履歴へ残す。
