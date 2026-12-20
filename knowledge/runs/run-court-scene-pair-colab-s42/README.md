# シーン5ペアのColab逐次実行・再開手順

#1581 / #1584の実行bundle。L4の1セッションで、入力照合 → P02の3更新probe →
scene-1〜4の再評価 → P02 / P03 / P12 / P13 / P23それぞれの学習・評価を順に実行する。
管理入口は `campaign.py run`。実行経緯は #1585、保存先の重複解消は #1635 を参照する。

session管理と終了判定は[tennis-colab](../../../.agents/skills/tennis-colab/SKILL.md)、
Driveの接続・管理方針は[tennis-drive](../../../.agents/skills/tennis-drive/SKILL.md)を使う。
先行の評価入口・manifestの契約はそれぞれ
[評価README](../../../src/tasks/court_detection/scaling/README.md#shared-synthetic-evaluation-manifest)、
[manifest bundle](../run-court-scene-pair-manifests-v1/README.md)を正本とする。

## 状態を確かめる

初回は保存済み状態がない。再開時は、担当親が前のjobの終了・異常終了・VM消失を確認してから進む。
`exec`の提出receiptだけでは完了しない。VMが残る場合は同じsessionの状態とログを確認し、
`unknown`ならskillの`recover`手順に従う。動いている同じcampaignを重ねて提出しない。

```bash
export RCLONE_CONFIG="$HOME/.config/tennis-lab/rclone-drive.dedicated.conf"
.venv/bin/python .agents/skills/tennis-colab/scripts/colab.py status \
  --session "$PAIR_PREVIOUS_SESSION" --job-id "$PAIR_PREVIOUS_JOB"
.venv/bin/python .agents/skills/tennis-colab/scripts/colab.py logs \
  --session "$PAIR_PREVIOUS_SESSION" --job-id "$PAIR_PREVIOUS_JOB" --lines 80
```

`PAIR_PREVIOUS_SESSION`と`PAIR_PREVIOUS_JOB`は前回の提出receiptから設定する。
VM消失時もDriveの小さな状態だけをローカルへ取得できる。初回はこの取得を省く。

```bash
PAIR_REVIEW_DIR=$(mktemp -d)
.venv/bin/python .agents/skills/tennis-drive/scripts/drive.py download \
  outputs/court_detection/campaign/scene-pair-5500-s384-colab \
  "$PAIR_REVIEW_DIR/state" --verify
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  knowledge/runs/run-court-scene-pair-colab-s42/campaign.py status \
  --state-dir "$PAIR_REVIEW_DIR/state"
```

`progress.json`の`stage / condition / latest_saved_update / started_at / updated_at / status`と、
`done/*.json`の一覧を見る。`status: completed, stage: complete`が全段階の完了。
さらに管理jobの`returncode: 0`と`drive_saved_at`を確認する。
`status: failed`、非0、VM消失は成功扱いしない。記録が古い場合も次のrunがDrive上の世代を再照合する。

`phase` は `restoring`（状態・入力・checkpoint復元）、`validating_inputs`（入力検証）、
`verifying_existing`（完了済み成果再照合）、`training`、`verifying_drive`（保存・Drive内容確認）を区別する。
評価実行には `evaluating` を使う。`operation / current_path` はその下位工程・対象。
ファイル処理は `completed_files / total_files / completed_bytes / total_bytes`、
入力の条件検証などは `completed_items / total_items` を見る。
`last_progress_at` は件数・bytes・学習step・工程が前進した最終時刻で、
単なる状態再記録の `updated_at` と区別する。`phase_started_at / elapsed_seconds` は現在の工程の経過時間。
件数は下位工程開始で0へ戻り、未判明の総数はnull。学習開始前を学習0stepの停止と推定しない。
trainer起動時のDataModule再検証も `validating_inputs / trainer_data_module` と表示する。
`training / first_batch` はtrainerの開始callback後で、最初のforward（有効ならcompile）を待つ状態。
最初のbatchが完了してから `operation: training` と実stepを更新する。

`actual_training_update` はbatch callbackが観測した実更新、`latest_saved_update` はDriveまで照合済みの更新。
checkpoint保存・検証中は前回の保存済みstepを保持する。ローカルの記録は同一工程内で最大1秒に1回、
Drive公開は工程遷移・完了と最大1分に1回へ制限する。batchごとの更新はローカルだけへ記録し、
Drive上の実stepは直近の公開時点の値である。生きたVMの最新状態にはVM内の `progress.json` を読む。
状態復元中もローカルの新しい進捗を保ち、前VMから取得した古い `progress.json` で上書きしない。

## 新しいVMから同じ管理コマンドを再実行する

以下はローカルの、このbundleを含むcommitをcheckoutした専用worktreeから実行する。
初回も再開も同じコマンドでよい。再開には前回と同じソース内容を使う。
`PAIR_REF`を最初の提出時に記録し、親の指示なしで別の実装へ更新しない。
入力完了印のidentityには`src` tree・`uv.lock`・`third_party/dinov3`と、
`campaign.py`・`runtime.py`の内容も含む。無関係なsrc変更でもidentityは変わるため、
再開commitと既存の入力完了印の扱いは親が確認する。不一致を無視して続行しない。
認証済みrclone設定の内容は表示しない。

### 一括再照合adapterを次回の再開へ適用する場合

#1801のadapter更新は、実行中のVM・jobへ適用しない。前のwriterの終了を確認してから、
#1581の担当親が次の `PAIR_REF` を選ぶ。科学的なソース・lock・DINOv3 treeは前回と同一に保つ。
新しいmain全体へ更新せず、元の固定refにこのPRのadapter差分だけを取り込んだrefを用意し、
両refの `src / uv.lock / third_party/dinov3` に差分がないことを確認する。
`campaign.py configs` とこのbundleのCPUテストを通したrefを指定して、以下と同じ管理入口から再開する。
Drive上の `done / saved / checkpoint` を編集・削除する移行作業は不要。

旧adapterの正確な内容は `campaign.ORIGINAL_ADAPTERS` で固定する。現在版かこの既知の旧版の組だけを
互換として扱い、科学コード・全入力・条件設定の一致を検証した上で、従来と同じinputs identityを計算する。
未知の版、混ざった版、科学コード・入力・順序・設定の変更は拒否する。旧 `done` のidentityと結果は書き換えない。
新しい `inputs.json` は実行したadapterの内容を記録し、`adapters/*.json` に互換identityの根拠と実行版を残す。
初回に新adapterで始めたrunも同じidentity方式を使う。科学条件の変更をこの互換性へ含めない。

完了済み評価は[Drive一括入口](../../../.agents/skills/tennis-drive/references/commands.md#閉じたdirectoryの一括取得照合)へ
`evaluation_files` の全期待path・SHA-256を渡してdirectoryごと再照合する。
ファイル集合の過不足と全byteのhashを検証し、その後もcheckpoint・設定・評価ID・順序・指標の意味検証を通す。
既存ローカルdirectoryの不一致を自動修復しない。原因を確認してから再取得する。

```bash
export RCLONE_CONFIG="$HOME/.config/tennis-lab/rclone-drive.dedicated.conf"
PAIR_REF=$(git rev-parse HEAD)
PAIR_SESSION="court-scene-pair-$(date -u +%Y%m%d-%H%M%S)"
PAIR_JOB=campaign
.venv/bin/python .agents/skills/tennis-colab/scripts/colab.py doctor --remote
.venv/bin/python .agents/skills/tennis-colab/scripts/colab.py start \
  --session "$PAIR_SESSION" --ref "$PAIR_REF" --gpu L4 --dry-run
.venv/bin/python .agents/skills/tennis-colab/scripts/colab.py start \
  --session "$PAIR_SESSION" --ref "$PAIR_REF" --gpu L4
```

L4の確保を確認し、次の**1つのexec**を提出する。`bootstrap.sh`が`uv sync --locked --python 3.11`、
`third_party/dinov3`の初期化、Drive入力の取得・照合、残りの全段階を前景で実行する。
`PYTHONDONTWRITEBYTECODE=1`と`TORCHINDUCTOR_COMPILE_THREADS=1`はscript内でも明示する。
同じVMで再提出する場合は、終了と保存を確認してから一意な`PAIR_JOB`へ変えて同じexecを使う。

```bash
.venv/bin/python .agents/skills/tennis-colab/scripts/colab.py exec \
  --session "$PAIR_SESSION" --job-id "$PAIR_JOB" \
  --runner-output outputs/court_detection/train/scene-pair-5500-s384-colab-probe/P02-s42 \
  --runner-output outputs/court_detection/train/scene-pair-5500-s384-colab/P02-s42 \
  --runner-output outputs/court_detection/train/scene-pair-5500-s384-colab/P03-s42 \
  --runner-output outputs/court_detection/train/scene-pair-5500-s384-colab/P12-s42 \
  --runner-output outputs/court_detection/train/scene-pair-5500-s384-colab/P13-s42 \
  --runner-output outputs/court_detection/train/scene-pair-5500-s384-colab/P23-s42 \
  --runner-output outputs/court_detection/evaluate/scene-pair-5500-s384-colab \
  --runner-output outputs/court_detection/campaign/scene-pair-5500-s384-colab \
  -- bash knowledge/runs/run-court-scene-pair-colab-s42/bootstrap.sh
```

入力は各VMの`/content/tennis-lab`以下に1回だけ取得し、同じVMでの再実行は既存bytesを照合する。
入力directoryは一括入口の一時directory、単一ファイルは`.fetching`へ置き、内容検証後に正式名へrenameする。
datasetの再取得を条件ごとに行わない。元の実画像val registryは
`outputs/court_detection/campaign/scene-diversity-6000-v1/evaluation/registry.json`。
pool・実画像store・重みはDriveの対応する`data/`・`ckpt/`から取得する。

最初の段階で実poolの`load_dataset_version(..., verify_images=False)`を必ず通す。
この引数でも画像shardとそのサイズ・内容検証が必要。ラップトップで既知の幾何の末尾桁差を
許容誤差・metadataだけの検証へ置き換えない。Colabでも失敗したら非0で止まり、
担当親が#1591の担当へ事実と環境を返す。入力取得・照合失敗後にprobeへ進まない。

## 設定・checkpointと完了判定

設定の基準は[完了したscene-2の解決済み設定](../run-court-scene-diversity-colab-scene-2-s42/resolved-config.yaml)。
5条件では`data.source`と`mixed.sources.synthetic_court`のtrain/val manifest、
`run.output_dir`、`run.artifact_store.remote_root`、`run.resume`だけを変える。
artifact storeの他の値も含め、項目ごとの照合でそれ以外の差を拒否する。
初回のresumeはnullで、各ペアは同じ事前学習重みから独立に開始する。
probe専用には3更新・validation/保存間隔3・warmup 0を明示して適用する。
本学習の33,160更新・間隔3,316・warmup 4,974には混ぜない。

`campaign.py configs`は入力取得やGPUなしで5設定の照合結果を表示する。
ローカル証拠は`local-config-audit.json`。実VMの設定とデータ来歴は
`configs/`・`config-audit.json`・`inputs.json`へ保存する。

既存4条件は、全条件にある前回bundleの`final-checkpoint.json`が指定する最終checkpointだけを取得する。
schema `court_scene_diversity_final_checkpoint_verification_v1`、対象condition、33,160更新を確認し、
同じbundleの`evaluation.json`のcheckpoint path・内容hashとの一致を必須にする。
保存済み設定・来歴・内容・実際の33,160更新を照合する。scene-2は`logs/version_1`、他は`version_0`。
既存の学習・評価treeには書き込まない。新しい9評価はすべて新experimentの出力へ保存する。

途中の新学習は、同条件のDrive inventoryから数値の更新数が最大の
`logs/version_N/checkpoints/update-XXXXXXXX.ckpt`を選んで取得する。
`last.ckpt`・best-val・`.uploading-*`は再開候補にしない。同更新の複数世代、別条件、
未完成/破損ファイル、実更新数・設定・データ来歴の不一致は拒否する。
最新ファイルが壊れていても古い世代へ自動で戻らない。
保存直後の`saved/*.json`がある世代は、その記録の内容とも一致させる。
`run.resume={role:artifact,path:court_detection/train/.../update-XXXXXXXX.ckpt}`で
optimizer・schedulerなどを復元する。最終checkpoint保存済みなら再学習せず、照合して評価へ進む。

`restarts/*.json`に再開checkpoint・更新数・未保存末尾の破棄され得る範囲を記録する。
VM消失後は、保存済み更新より後で次の保存境界までのうち、どこまで実行したかは確定できないため、
`actual_last_update: null`を保持する。最初の開始も更新0からのattemptとして記録する。
mid-epochのDataLoaderの位置・worker RNGを厳密には継続しないという前回と同じ制約がある。
同じ条件と学習予算を保つが、連続実行とのbatch列・数値の完全一致を保証しない。

学習runnerがcheckpointの保存直後にrcloneへ公開し、bundleのhookが保存済みbytesと内容を照合して
`saved/*.json`と進捗を更新する。完了印は成果物の検証・Drive保存の後に公開する。
再実行では完了印の入力identityとcheckpoint/evaluationの内容を照合して飛ばす。
各VMの入力照合は、入力の完了印があっても再度行う。
完了印だけが欠けた最終checkpoint・有効なevaluationは照合・保存して採用する。
未完了の評価directoryは`partial-evaluations/`に保存し、新しいdirectoryで評価し直す。
照合・学習・評価・保存の例外は最上位まで伝播し、後続段階へ進まない。

## 宣言する保存先と出力形式

以下はrepo相対pathで、Driveでは先頭に`gdrive:tennis_lab/`を付ける。

| 用途 | 保存先 |
|---|---|
| 新5学習 | `outputs/court_detection/train/scene-pair-5500-s384-colab/<P02/P03/P12/P13/P23>-s42` |
| probe | `outputs/court_detection/train/scene-pair-5500-s384-colab-probe/P02-s42` |
| 全9評価 | `outputs/court_detection/evaluate/scene-pair-5500-s384-colab/<scene-1/scene-2/scene-3/scene-4/P02/P03/P12/P13/P23>-s42` |
| 設定・完了印・進捗・再開記録 | `outputs/court_detection/campaign/scene-pair-5500-s384-colab` |

上のexecでは、4用途の全treeを`--runner-output`で宣言する。これは学習runnerに限らず、
コマンド自身が実行中のDrive保存を所有する宣言である。workerはprocess終了後にだけ残りを保存する。
これらのtreeやその祖先・子孫を`--persist`へ追加しない。同じtreeへworkerの周期コピーと
bundleの公開が並行すると、Driveに同名folderができ、内容照合も再開も曖昧なpathで停止する（#1635）。

| tree | 実行中にDriveへ保存する処理 | 公開のタイミング |
|---|---|---|
| 新5学習・probe | 学習subprocessのartifact store | `PublishingCheckpointIO`の保存直後と、同じthreadの同期callbackによるログ・設定の保存 |
| 状態 | bundleの`ColabBackend.publish` | 進捗・再開記録・checkpoint検証記録・完了印を書いた直後 |
| 評価 | bundleの`ColabBackend.publish` | evaluator終了後、結果全体の照合が通ってからdirectoryを公開 |

bundleの親processは学習subprocessの終了を待つ。その間の状態更新はsubprocessのcheckpoint hookが
行い、親と並行に公開しない。学習開始前の退避設定もsubprocess内でrunner開始前に保存する。
Colab workerが実行中に周期保存するのは、別treeの`operations/colab/<session>/<job-id>`の
コマンド・stdout・状態だけである。通常終了・失敗終了とも、process終了後に全宣言treeを回収する。

VMが消えた場合、この終了時回収は行われない。保存・検証済みcheckpointより後の更新と、
最後のrunner同期以後のログは失われ得る。実行中の評価はまだbundleが公開していないため、
その評価の途中結果も失われ、同じ条件の評価をやり直す。過去の公開済み評価・完了印は再照合して使う。
状態treeの`configs/*.yaml`は入力準備でローカルに生成するが、bundleは個別には公開しないため、
終了時回収前にVMが消えるとそのVMで作ったコピーは失われ得る。再開時に固定設定から再生成し、
公開済み`inputs.json`・`config-audit.json`のidentityを照合する。
各記録を書いてから公開が完了するまでの間にも未保存の窓があり、完了印だけで成果を採用しない。
checkpointの公開後に保存記録や完了印を失った場合は、既存のcheckpoint内容検証から回復する。

各評価の`evaluation.json`は`court_data_scaling_evaluation_v2`。
実画像val 2,211枚と合成val 2,439枚を、9条件共通のID・順序・batch 8で検証する。
`--synthetic-eval-manifest`で`eval-4scene.val.subset.json`を指定し、
`splits.synthetic_court-val.scenes`と`scene_macro_mean`、実画像の5指標を保存する。
集計値・順序・最終checkpointの来歴と、評価JSON・定性PNGの内容を完了印に束ねる。

全段階終了後、担当親がjobの`returncode=0`と`drive_saved_at`を確認し、保存済み状態の
`stage=complete / status=completed`を確認してからsessionを停止する。

```bash
.venv/bin/python .agents/skills/tennis-colab/scripts/colab.py status \
  --session "$PAIR_SESSION" --job-id "$PAIR_JOB"
.venv/bin/python .agents/skills/tennis-colab/scripts/colab.py stop --session "$PAIR_SESSION"
```

## CPU検証

以下は現行版の手順。移動前の固定版を再現する場合は、Colab の試験だけ
`tests/unit/skills/test_tennis_colab.py` の同名の関数を指定する。

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=. bash .agents/ops/pytest_locked.sh -n 2 \
  knowledge/runs/run-court-scene-pair-colab-s42/test_campaign.py \
  tests/e2e/skills/test_tennis_colab.py::test_runner_output_has_one_live_writer_and_is_salvaged_after_exit \
  tests/unit/tasks/base/training/test_artifact_store.py::test_checkpoint_io_publishes_after_local_serialization \
  tests/unit/tasks/base/training/test_artifact_store.py::test_colab_declared_output_accepts_matching_rclone_store \
  tests/unit/tasks/base/training/test_artifact_store.py::test_colab_declared_output_rejects_local_or_wrong_remote \
  tests/e2e/tasks/court_detection/test_evaluate_ablation.py \
  --durations=0 --durations-min=0
```

実行コストとnodeは`test-results.json`を参照する。モデル学習とDriveは小さいファイルfixtureと
偽関数で代替し、checkpoint adapterだけは小さい実torchファイルを使う。
既存4条件のcheckpoint解決はrepo内の実在bundleを読み、保存済み設定・評価・親の照合記録との整合と、
scene-1・scene-2の`training-completion.json`とのpath・内容hashの一致を確認する。
`test_runbook_gives_each_publisher_one_live_drive_writer`は、READMEのexecを実CLI parserで読み、
bundleの公開adapterと学習・probeのartifact store設定の保存先を照合する。
学習5条件・probeはworkerと同形式の`TENNIS_COLAB_ARTIFACT_ROOTS`を実際の
`build_artifact_store`へ渡し、公開先URIと宣言の完全一致を必須にする。
状態・評価は子directoryへ公開するため、公開先を含む`--runner-output`が1つであることを検査する。
全treeで重なる`--persist`も拒否する。
`test_training_outputs_reject_inexact_declarations`は、学習・probeの6宣言それぞれについて、
祖先directory・別条件pathへの変更を実factoryが拒否することを12ケースで確認する。
storeの構築までを実行し、rcloneコマンドやDrive通信は行わない。
実poolの全経路読込、実9モデルの評価、L4のprobe・学習は担当親の実行工程で確認する。
