# Local GitHub Actions runner

この構成は、公開リポジトリ `Motoki0705/tennis-lab` のagy疎通（[AGY smoke](#手動の疎通)）を
WSL2上のself-hosted runnerで実行する。通常のPR CIは引き続きGitHub-hosted runnerで
実行し、ローカルrunnerはリポジトリownerが手動実行したジョブだけを受け付ける。

## GitHubでの1回限りの設定

1. Repository **Settings → Actions → Runners → New self-hosted runner** を開き、
   **Linux / x64** を選択する。表示された `config.sh` コマンド中の
   1時間有効な登録トークンを、次節のインストーラーへ貼り付ける。GitHubが表示する
   download/configコマンド自体は実行しない。
2. **Settings → Actions → General → Workflow permissions** が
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
- queue学習を `/var/lib/tennis-lab-actions/gpu.lock`
  から導出される2-slot protocolで調停する。
- main、`.gate`、`.slot-0`、`.slot-1`の4つのGPU lockを
  `tennis-actions`専用として作成する。

D:/E:切替時の再導入・sudoコマンド・停止対象と順序は、上記ストレージ規約の正本を参照する。

queue runtimeの配置は `install_queue_bundle.sh` に集約している。リポジトリ側の変更は自動では届かない。
導入済みの配布物が古くないかは、sudoなしで次のコマンドで調べる。古いファイルを表示し、あれば終了値1を返す。

```bash
bash scripts/github_actions/install_queue_bundle.sh --check /opt/tennis-lab-actions/bin
```

古ければ、CIキューのworkerを止めてから再インストールする。
[動作中のworkerと版の扱い](../../.agents/skills/training-queue/reference/internals.md#updating)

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

GitHubの **Actions** タブから **AGY smoke** を手動実行する（[手動の疎通](#手動の疎通)）。
runnerと一緒に導入するtraining queue serviceの動作は次のとおり。

`half`は同じGPU上の論理slot予約であり、MIG分割やVRAM上限ではない。
queueは`CUDA_VISIBLE_DEVICES`を変更しないため、2つの`half` jobが同時にGPU全体を
参照する。各jobが同時実行に収まることを利用者が確認する。

学習本体はsystemd queue内で実行し、状態・ログ・run checkoutは次へ保存される。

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

runnerのagyは `tennis-actions` のGoogleアカウントログインを使う。
固定版の導入とログインはデスクトップで人間が行う。runnerの導入スクリプトとは独立している。
Linux x64のversion・版付きURL・sha256・モデルの正本は
[`agents.conf`](../../.agents/ops/lib/agents.conf) の `AGY_VERSION`, `AGY_URL`,
`AGY_SHA256`, `AGY_MODEL`。環境変数でこれらを上書きしない。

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
merge後に導入コマンドを再実行し、疎通が成功することを確認する。

### 手動の疎通

ログイン後、repository ownerがGitHubの **Actions → AGY smoke → Run workflow** で **main** を選ぶ。
[`agy-smoke.yml`](../../.github/workflows/agy-smoke.yml) は手動起動だけを受け付け、ownerとmainをjob開始前に確認する。
checkoutのcredentialは永続化せず、GitHub tokenの権限はcontents・issues・pull requestsの読み取りだけにする。
既存の `self-hosted, linux, x64, tennis-lab` runnerを使うため、デスクトップの停止中は待機する。

workflowは軽量なjsonschema環境で `agy_smoke.py` から共通部品を呼び、
`.github/ISSUE_TEMPLATE/06_context.md` の `##` 見出しを読み取り、実際のファイルと結果を照合する。
job summaryに観測した版・モデル、usage、CLIの所要時間と版の確認を含む所要時間、
試行/拒否件数と引数を伏せたコマンド形式を出す。失敗時も取得できた件数を残す。
log・prompt・会話ID・認証情報・コマンド全文をartifactへ公開しない。
通常の読み取りも使い捨てworkspaceにテンプレートをコピーして実行する。
非公開の生stream・hook判定・捕捉結果は成功・失敗・timeoutとも
`${XDG_STATE_HOME:-$HOME/.local/state}/tennis-lab-agents/agy-smoke/run-*/` に残し、作業workspaceは片付ける。
認証・モデル・版・構造化出力のいずれかで失敗したら修正して手動でやり直す。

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

## セキュリティ境界

GitHubは、公開リポジトリのself-hosted runnerではforkのPRからホストを侵害されうると
警告している。このためrunnerを使うworkflowには`push`、`pull_request`、
`pull_request_target` triggerを置かず、ownerと信頼されたmain refをjob開始前に確認する。

- [GitHub: Adding self-hosted runners](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners)
- [GitHub: Secure use reference](https://docs.github.com/en/actions/reference/security/secure-use)
- [Microsoft: Use systemd to manage Linux services with WSL](https://learn.microsoft.com/en-us/windows/wsl/systemd)
