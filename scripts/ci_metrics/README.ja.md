# CPU CIの計測

[English](README.md) · [简体中文](README.zh-CN.md)

[CI](../../.github/workflows/ci.yml) は計測ランナーから `spin test --unit-ci` を実行します。
対象は[テスト方針](../../tests/README.md#ci-とローカル実行)に従います。
[Spin](../../.spin/cmds.py) がパスと marker 式を渡し、各 worker の [unit_plugin.py](unit_plugin.py) が
収集ファイルと選択前後の対象 node ID を照合します。ランナーは worker 間の一覧、実行 phase、JUnit の一致を検証します。
`Python` は `Lint` と `CPU Unit` の両方の成功を要求します。

収集規則は `pyproject.toml` と照合し、[実行時の検査](unit_boundaries.py) で子プロセスの起動、
ソケットの接続・待ち受け、Lightning の学習・評価ループを拒否します。
pytest 開始前の準備失敗時にも、runner 情報と各工程の結果を `preparation.md` に記録してアップロードします。

[#4762 試験移動の対応表・故障注入・基準超過の実測](4762/evidence.md)

## レーン登録表と計画

[ローカルの push 前検査](prepush.py) はファイル単位の規約検査を [lanes.json](lanes.json) から読みます。
[分割ツール](sharding.ja.md) は過去の計測の検証に使えます。
`cpu-file-times.json` にはストレージ復旧の収集試験が読む 2 ファイルの実測値だけを残しています。
比較には当時のプロファイルを明示してください。CI はどちらのファイルも読みません。

## Push 前の規約テスト

コミット後、作業worktreeのルートで変更に関係する規約テストを実行します。

```bash
.venv/bin/python -m scripts.ci_metrics.prepush
.venv/bin/python -m scripts.ci_metrics.prepush --list src/tennis_scene/installation.py docs/installation/README.ja.md
```

既定は `origin/main...HEAD` のコミット済み差分です。別の比較元には `--base REF`、
差分を直接渡すときにはリポジトリ相対パスを使います。名前変更は新旧両方のパスで判定します。
選択時にはレーンに登録済みの規約テストの依存先を使い、architecture・設定・導入文書・再現手順などの
検査には [ローカル入口](prepush.py) の条件も適用します。出力には HEAD・比較元または入力パス・
各suiteの選択理由・pytestの終了コードと所要が含まれます。`--list` は選択内容を表示します。
pytestの実行は [ローカルjobの共有資源枠](../../.agents/ops/lib/README.md#ローカルジョブ) を使います。

PR CIで未選択の規約テストが失敗したら、失敗したnode ID、CI runとattemptのURL、
該当HEADの選択出力をPRに残し、選択規則の不具合として記録します。

## 追加のテスト実行環境

公開 loss のローカル検証には固定済み `third_party/DINO` を初期化し、
`.venv/bin/python -m scripts.ci_metrics.prepare_dino_cpu --output .ci-dino-cpu` を実行します。
`TENNIS_LAB_DINO_EXTENSION` に `.ci-dino-cpu/MultiScaleDeformableAttention.so` の絶対パスを設定します。
CPU で実際の matcher と loss を読み込めます。attention の forward と backward は例外のままです。
ブラウザ検証には `npm ci --prefix scripts/ci_metrics` と
`scripts/ci_metrics/node_modules/.bin/playwright install chromium --only-shell` を使います。
リポジトリ直下で次を実行します。

```bash
PLAYWRIGHT_MODULE="$PWD/scripts/ci_metrics/node_modules/playwright" \
  bash .agents/ops/pytest_locked.sh -n 0 tests/e2e/development/test_javascript.py::test_detection_refresh_race_in_chromium
```

GPU・ローカル資産の検証は[ローカル runner の使い方](../github_actions/README.md#使い方)を参照してください。

## 固定したシステム実行環境

版・URL・期待SHA-256の正本は [`system-deps.json`](system-deps.json) だけです。
hostに別版があっても、installerは固定版を使います。

- ffmpeg: [FFmpeg-Buildsの月末GPL静的Linux x86-64版](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/tag/autobuild-2026-10-31-12-59)、n8.1.3、libx264付き。旧BtbNのprojectで、現在はFFmpeg-Buildsへredirectされます。月末assetの保持期間は2年なので、2028年10月より前に更新してください。
- rclone: [公式v1.76.0](https://downloads.rclone.org/v1.76.0/)。署名付きSHA256SUMSとrelease公開鍵をmanifestとともに保存します。準備のたびに隔離GPG keyringで署名と固定fingerprintを検証し、archiveのpinを署名済みentryと照合します。keyserverと実行時のchecksum探索は使いません。[上流の署名仕様](https://rclone.org/release_signing/)を参照してください。

取得は接続15秒・curl全体180秒・retryなしで終了します。展開・実行前にSHA-256を照合し、
`.ci-system-deps-cache` にあるarchiveも再照合します。cache破損時も別取得へ切り替えず失敗します。
指定されたbinary memberだけを取り出し、版とlibx264を検査してから `GITHUB_PATH` へbinを公開します。
sudo/apt、別配布元、host binaryへのfallbackはありません。

更新担当は `Motoki0705` です。pin更新時は上流release/digestとrclone署名/fingerprintを確認し、
必要なら署名済みsumsを更新し、実binary全件・取得時の故障注入を再実行します。
不一致が起きたchecksumを自動更新しません。localでの準備:

```bash
bash scripts/ci_metrics/install_system_deps.sh
export PATH="$PWD/.ci-system-deps/bin:$PATH"
```

## テスト増減とコストの警告

過去の分割実行の集約には `growth.json` と `growth-summary.json` があります。
現在の計測では `inventory-details.json`、`results.json`、`summary.json` 内の fixture 時間を使い、
[テスト予算](../../tests/README.md#ケース数と実行時間)と照らし合わせます。

## 自動 CI の一時停止と復帰

停止が承認された場合は `ci.yml` の `name: CI` の直後に次の `run-name` を追加し、`on` を下記に置き換えます。ジョブと `Python` の成功条件は変えません。理由・担当・復帰条件を停止用 PR に記載してください。

```yaml
run-name: Manual CI (automatic runs paused)
on:
  workflow_dispatch:
```

1. 各変更をコミットした後、下記の検査を行います。停止表示のない手動専用設定、片方だけの自動実行、パスによる選別は拒否されます。必須チェックを満たせない場合は適用を止め、管理者に相談してください。
2. 停止版が main に入ったら、修正版の対象ブランチを選んで Actions の CI を手動起動します。対象 SHA が一致し、Lint・CPU Unit・Python が成功し、Unit の件数が正で収集エラー・skip・照合不一致がないことを確認します。失敗したら停止状態で修正を続けます。
3. 復帰用 PR で停止変更だけを戻し、下記の検査を再実行します。PR と main への push の両方で新しい SHA に対する自動実行と集約成功を確認します。停止中に作られた既存のブランチには停止設定が残るため、該当 PR の設定も揃えます。

```bash
actionlint .github/workflows/ci.yml
.venv/bin/python -m scripts.ci_metrics.prepush --base origin/main
```

## 実行・中断後の回収

CI の CPU Unit を同じ4並列で計測します。ローカルで並列数を制限する場合は `--workers` を変更します。

```bash
.venv/bin/python -m scripts.ci_metrics run --output /absolute/new/output --workers 4 -- --unit-ci
```

末尾の `-- --unit-ci` を外すと、Integration・E2E を含む従来の CPU 計測になります。Unit 専用の収集監査・skip 拒否は適用されません。

出力先は空である必要があります。repoのpytest並列実行方針に合わせ、既定では
ホスト共有lockを取得せず、`PYTEST_LOCK` も使いません。明示的に調整する比較計測だけ、
`--lock /absolute/path` で同じpathを指定した計測同士を直列化できます。通常のpytestは
排他対象にならないため、ホストの競合負荷を記録し、同条件で比較してください。

lock待ちを含め、起動後のsourceは固定します。待機中に変わった場合は、import済みの計測
コードが古いまま動かないよう新しいprocessで起動し直します。

部分実行は `-- tests/unit/utils/geometry/test_angles.py` のように指定します。追加引数があれば
`full_cpu_target` はfalseとなり、全件baselineにはできません。worker、marker、JUnit、
出力先、pluginを追加引数で上書きしないでください。

実agentのHerdr/session識別子と、外側pytestのworker識別子・オプションはテスト子process
からだけ除きます。呼出元の環境は変わりません。setup失敗やsetup skipでcall reportが
ないのは正常で、失敗・skipとphase欠測を区別します。signalはpytestのprocess group全体へ
転送し、cancelとして保存します。強制killやrunner消失では終了記録が残らないことが
あります。テストを再実行せず、残った証拠から集計できます。

```bash
.venv/bin/python -m scripts.ci_metrics report --output /absolute/partial/output
```

`run` はpytestの非0終了を保持します。pytestが成功しても計測に欠損があれば終了値2です。
`report` も成功した観測を確立できなければ終了値2です。欠損を別runで埋めません。
cancelや起動失敗でテストcommandが始まらなかった場合、`run.json` のテスト終了値は
nullです。CLI自体のsignal/error終了値とは分けます。

## 成果物と時間の意味

| 成果物 | 内容 |
|---|---|
| `environment.json` | revision・未commit差分、command、依存版、OS/image、CPU/affinity、RAM、worker/thread、run/attempt、cache、開始時負荷 |
| `run.json` | 要求・開始・終了、lock待機、終了値/signal、実行中のsource整合性 |
| `events-*.jsonl` | processごとにflushした収集・除外nodeid、収集失敗/skip、worker収集、fixture setup、各phase、終了 |
| `inventory.json` | 選択されたnodeid。すべてのworkerで順序も含め一致を確認 |
| `inventory-details.json` | schema 1のoriginalname/callspecを含む収集詳細、または欠測理由。lane実行ではUを保持 |
| `lane-plan.json`, `shard-*.json`, `cpu_universe` event | 固定要求、U/R/D、レーン選別前の独立収集証拠。[分割](sharding.ja.md#証拠と失敗)を参照 |
| `results.json` | nodeごとの成功・skip・失敗・xfail・xpass・未完了とphase時間 |
| `junit.xml`, `pytest.log` | 独立したJUnit件数・identity・時間照合、標準durations出力 |
| `summary.json`, `summary.md` | 完全性、process起動/収集、file/fixtureごとの寄与、結果件数 |
| 集約の `coverage.json`, `artifacts.json` | coverage判定、plan/shard/集約のattempt、検査済みREST artifactのID・name・作成時刻・sizeまたは一覧エラー。[分割](sharding.ja.md#証拠と失敗)を参照 |
| 集約の `growth.json`, `growth-summary.json`, `growth-summary.md` | 監査済みの要求対象の観測と参考の増減/コスト比較。[警告](#テスト増減とコストの警告)を参照 |

`full_cpu_baseline` は既定の全CPU対象と成功した観測の両方を必要とします。
runner/session/JUnit欠測、worker収集不一致、phase欠落・重複、JUnitとの件数・identity・
時間の不一致、実行中のsource変更があれば不成立です。失敗とcancelは成功にしません。
収集中のmodule skip/errorは選択nodeidに対応しない場合があるため別eventです。

UTC時刻はActionsとの対応に使います。command、lock待機、起動、収集、後処理の区間は
同じhost上の `time.perf_counter` で測り、host時計の補正に影響されない経過時間を残します。
後処理の起点は最後のworker phase reportです。実時刻の差と単調時計の経過時間との差も
別に保存します。単調時計の観測が欠けた区間は未確定とし、成功baselineにはしません。
実時刻の引き算で埋め合わせません。

phase時間は**worker間の経過時間の合計**で、CPU時間やjob実時間ではありません。
起動はPython/spin/pytestからplugin importまで、worker収集はsession開始から収集完了まで
です。各timestampとcontrollerが全worker収集を受信した時刻も保存します。後処理は最終
phase終了からcommand終了までです。fixtureは依存解決後の実setup回数・時間・失敗を
観測します。finalizerはtest teardownに含まれます。fixture setupはtest setupの内数であり、
加算しません。共有fixtureはscopeのnodeへ帰属させ、全consumerへ重複配賦しません。

RSSはpytest controller/workerの**単一processの最大high-water値**（Linux KiB）です。
テストの子processは含まず、process treeの同時ピークや必要メモリ合計ではありません。
eventの直列化/flush時間とreport生成時間を記録します。write時間は計測overheadの下限です。
全体overheadは同じlock・環境で小suiteの計測あり/なしを交互に実行し、command・全標本・
失敗も残して確認します。起動時間が支配する小標本から全件のoverheadを推定しません。

## Actionsのattempt

テスト失敗時も attempt ごとに `cpu-unit-<run>-<attempt>` を保存し、`summary.md` を表示します。
全 runner 時間と後処理時間を確定するときは workflow 終了後に取得してください。

```bash
.venv/bin/python -m scripts.ci_metrics fetch-actions --repo Motoki0705/tennis-lab \
  --run-id 39767861734 --output /absolute/new/actions
.venv/bin/python -m scripts.ci_metrics actions --input /absolute/new/actions/actions-raw.json \
  --output /absolute/new/actions
```

`fetch-actions` は読み取り専用 `gh api` で全attemptと各attemptの全job/pageを取得します。
`--attempt` は暫定snapshotを1件指定します。取得成功でも計測が完了したとは限らず、
`complete_measurement` と `successful_observed_checks` を確認します。`actions` は欠測・
不完全データで終了値2です。入力はattempt固有のREST fieldを持つ `{run, jobs}` の配列で、
任意の `requested_at`、`cache_condition`、出典を保持できます。重複attemptは拒否し、
以前のattempt欠落は一覧化して全attempt累計runner時間を未確定にします。

queueはattempt起点→最初のjob開始と、各job作成→開始を分けます。attempt 1の起点は
`created_at`、再実行は要求時刻を取得できないことが多いため `run_started_at` を**代理値と
明記**します。独立に観測できた場合だけ `requested_at` を渡します。check完了時間は起点から
指定checkすべての完了まで（既定 `--check Python`、複数指定可）です。失敗/cancel attemptや
並行した別jobも含む**全jobのrunner時間の和**とは分けます。

stepはcheckout、uv/cache/install、apt、lint、pytest、post、その他を分け、元の時刻と結論を
保存します。時刻欠測は理由付き未確定値で、0秒の成功にはしません。skipはskipのままです。

中央値とp95は成功し計測が完了したattemptだけを用い、nとnearest-rank式
`sorted[ceil(0.95*n)-1]` を記録します。n<20のp95は参考値です。結果件数とrunner累計には
失敗/cancelも含みます。revision・runner・cache・inventoryが異なる観測は改善前後として
比較しません。後の成功を前の失敗へ黙って置き換えません。

## 比較条件

job構成比較ではsource、inventory、runner image/CPU/RAM、依存、worker/thread、cache、
競合負荷を固定します。テスト統合ではinventory自体が変わるため、削除case→維持する
不具合/境界契約の対応、初期化・fixture/CLI回数、setup/call/teardown時間を記録します。
寄与時間は重なる場合があり、そのままjob実時間の削減幅ではありません。上記の全件実行
経路を維持します。候補とbaselineの根拠は [baseline.ja.md](baseline.ja.md) を参照。

APIの正本は [pytest hooks](https://docs.pytest.org/en/stable/reference/reference.html#hooks)、
[Actions attempt API](https://docs.github.com/en/rest/actions/workflow-runs#get-a-workflow-run-attempt)、
[`setup-uv`出力](https://github.com/astral-sh/setup-uv#outputs)です。
