# Driveの資産・成果物管理方針

この文書を、tennis-labのGoogle Driveにおける配置、版管理、整理、移行、保持の正本とする。
特定の実験やColabだけに閉じない。タスクやデータが増えたときは必要な規約をここへ追加し、
呼び出すスキル・READMEにはリンクを置く。

## 役割と実際の保存場所

ローカルのroot・相対path契約は [タスク出力規約](../../../../src/tasks/OUTPUTS.md) を参照する。
D:/E:のローカル配置・ミラー・取得・保持は [storage-tier](../../../ops/storage_tier/README.md) を参照する。
Driveもその役割に対応させる。rootの既定値はCLIが所有し、タスク名・実験名・データ版を
スクリプト内の列挙値にしない。

| 役割 | Drive root相対の配置 | 内容 |
|---|---|---|
| DATA (`paths.data_root`) | `data/<DATA相対path>` | 元動画、同期済みクリップ、配布・生成dataset、付属manifest・split |
| CHECKPOINT (`paths.checkpoint_root`) | `ckpt/<CHECKPOINT相対path>` | 採用・事前学習重み、推論用のbody modelと補助資産 |
| EXTERNAL_ASSET (`paths.external_asset_root`) | `third_party/<EXTERNAL_ASSET相対path>` | Driveを配布元とする外部資産 |
| OUTPUT (`paths.output_root`)・ARTIFACT (`paths.artifact_root`) | `outputs/<task>/<purpose>/<experiment>/<run-id>` | 実験の書き込み先と、評価・可視化・再開で読む同じ成果物 |
| 配置・採用前の候補 | `staging/<operation-or-asset-id>` | 検証・移行中のコピーや候補資産 |
| 遠隔実行の運用記録 | `operations/colab/<session>/<job-id>`、`operations/meiji-ia/<session>/<run-id>` | コマンド、接続・実行状態、heartbeat、stdout、保存receipt |

WSL・Colab・meiji-iaでは、取得したディレクトリを各roleの絶対rootに対応させ、
設定に使うrole相対pathを揃える。既存の学習結果を読む場合はARTIFACTを明示する。
PLCSの既存 `paths.external_asset_root=ckpt` は、取得済みの `ckpt/body_models/` を
読むための設定として使い、Drive上の配置はCHECKPOINTの規約に従う。
Gitで管理する外部ソースは固定gitlinkで取得し、CUDA拡張は各実行環境でビルドする。
外部ライブラリ固有の配置が必要なときは、取得単位と展開先を実行設定で明示する。

新しい種類が必要なら、所有するタスク、消費側、寿命を示して規約を拡張する。
最上位階層は継続して使う役割に割り当てる。
運用記録には対応する実験成果物のpathを記録し、session終了後も障害調査と来歴確認に使う。
root・path・運用記録はcredentialを含まないものを使う。Drive上の対象はpathとIDを照合して特定する。

## 入力資産の版と由来

確定したdataset・checkpoint・外部資産は内容を固定する。取得元、内容、split、座標系、
教師や生成条件が変わる場合は、意味の分かる資産名と版を付けて新しい場所へ保存する。
実験成果物は `<experiment>/<run-id>` で試行を区別する。

Tennis Scene標準の `ckpt/tennis_scene/standard-v1/` は
[導入カタログ](../../../../src/tennis_scene/installation_assets.py)に基づく16点を同じ相対pathで固定する。
取得した `standard-v1/` を `paths.checkpoint_root` に指定する。
SMPL-X/Hなど登録・同意を要する資産は、取得条件を満たした本人の非公開Driveに保管する。
資産ごとの入手・利用条件は[導入案内](../../../../docs/installation/README.ja.md#第三者の重みbody-model)を参照する。

既存の `dataset.json`、checkpoint設定、run manifestが持つ情報を正本として使う。
同じ件数・hash・split一覧を別の台帳へ手作業で複製しない。必要なら元manifestへの参照と
digestを記録する。少なくとも次を追跡できるようにする。

- 資産またはrunの識別子、種類、版、実際のDrive IDとroot相対path。
- 出自（配布元、生成run、Gitの版）と、参照するmanifest/config。
- 内容のdigest、ファイル数・サイズ、確認日時。同名や同サイズだけを内容一致としない。
- 読み取り用の確定資産か、書き込み中・候補・中断runか。

既存manifestで足りない情報だけを、その資産に付随する小さなmetadataへ追加する。
独自metadataにはschemaの版を持たせ、未知の版を旧版として解釈しない。
全タスク共通の巨大な台帳やdatabaseを、単発の追加だけを理由に作らない。

`inventory` はある時点の観測であり、dataset宣言やrunの成否を上書きする正本ではない。
必要なsubtreeに範囲を絞り、新しいファイルへ記録する。ID/hashと曖昧なpathも残す。

## 一括取得の期待manifest

一括取得は確定済みディレクトリ単位で行う。期待manifestは対象の隣の
`<ディレクトリ名>.files.json` に置く。例えば `ckpt/tennis_scene/standard-v1.files.json` は
`standard-v1/` の取得に使う。JSONは `schema_version: 1` と `files` を持ち、
`files` は取得単位内の全相対ファイルpathから小文字64桁のSHA-256への対応とする。
既存の正本manifest、公開カタログ、または信頼する原本のbytesから生成し、配置先を照合してから公開する。
manifest自体のSHA-256、来歴、対象のID、件数、バイト数を配置receiptに記録する。

sidecar全体の期待SHA-256は、repoで追跡する [manifest-pins.json](manifest-pins.json) を正本とする。
`schema_version: 1` の `manifests` に、取得単位のDrive root相対path（末尾スラッシュなし）と
sidecarのbytesのSHA-256（小文字64桁）を記録する。新しい版を配置するときは、Driveに置いた
sidecarを配置時の原本と照合し、確定した値を新しい版のpathとともにPRで追加する。
同じ版のpathと期待値は固定する。配置receiptとissueコメントには配置の経緯と検証結果を残す。

取得側は承認済みのrepo commitから一覧を取り出す。`download-tree --manifest-pins` は、
その一覧の期待値でDrive上のsidecarのSHA-256を照合し、一致したsidecarで取得単位の全ファイルの
集合とSHA-256を検証する。[取得・照合の手順](commands.md#閉じたdirectoryの一括取得照合)を参照する。
実行中の `last.ckpt` やheartbeatは保存receiptで追跡し、確定した世代または終了後のrunを一括取得単位にする。

## 実行中と確定済みの成果物

checkpointは生成後にDriveへ保存し、ログ・設定なども周期的に保存する。
まずDriveへの接続・書き込み先・空き容量を確認する。保存失敗をVM内のみの成功として処理しない。
共通training runner / ArtifactStoreを使い、モデル本体へ保存責務を持ち込まない。
共通runnerの `run.artifact_store` には、OUTPUTに対応するDrive上のrunディレクトリを指定する。
runnerがcheckpointを公開し、遠隔実行側が運用記録と最終保存の状態を管理する。

実行ごとにrun IDとGitの版、入力dataset/checkpoint、解決済み設定、環境、状態を記録する。
途中runと完了runを、ディレクトリの存在だけで判定しない。
同じ設定のcheckpoint再開はrun/attemptの関連を記録し、コードや施策の変更は新しいrunとして区別する。

任意のPython/shell処理は、成果物が出るローカルpathとDrive保存先を明示する。
checkpointを生成しないプログラムに、プロセスそのものを復元できると約束しない。
Colab VM消失後の学習再開には、Drive上の完了したcheckpointと対応する設定を使う。

成果物は依頼に応じてローカルへ回収する。採用checkpointを `ckpt/` へ置く場合は
選定理由と由来runを残し、元の学習成果物を移動して消さない。

## 整理と配置変更

入力を消費する設定・実行中の書き込み・再現記録を確認してから整理する。
標準的な移行は次の順とする。

1. 対象subtreeをinventoryし、ID・内容・参照元・不足を確認する。
2. 移行先と命名、影響する参照、必要容量を示す。未知の分類はこの段階で相談する。
3. 新しい場所へcopyし、内容を検証する。既存の移行先へ曖昧に結合しない。
4. 消費側の設定・manifest参照を切り替え、読み取りを確認する。必要な移行記録を残す。
5. 元の資産を削除する場合は、明示された対象だけtrashへ移す。

単純な改名・移動で参照更新が不要と分かっている場合は、検証付き `move` を使える。
中断・途中失敗時は [CLIの復旧手順](commands.md#失敗後の復旧) に従う。
同名folderが複数ある場合はIDと由来を提示して正本を決める。自動dedupeで内容を統合しない。

## 保持と削除

入力資産・確定済み結果・中断runを、容量確保のために自動削除しない。
学習frameworkのcheckpoint間引きがDrive側の削除へ伝播する設定も、明示依頼なしに使わない。
共通training runnerで新しいColab runを作る場合は`training.checkpoint.save_top_k=-1`として
保存済みの世代を保持し、最良checkpointの選択と削除を分離する。`last.ckpt`の更新は
再開用の可変ファイルとして扱い、採用した世代別checkpointを置き換えない。
大きいもの・重複候補・参照されなくなった候補を可視化し、依頼された対象だけtrashへ移す。
ゴミ箱内のファイルも容量を使う。trash操作を容量解放完了と報告しない。
ゴミ箱全体の空化・永久削除・共有設定変更は通常操作に含めない。

将来保持数や保存期間を自動化する場合は、対象role、保護条件、参照検査、候補表示、
復旧方法を明記してこの方針を拡張する。学習frameworkのcheckpoint保持設定も記録する。

## 既存配置の読み取り

`colab-live/`、`colab-runs/`、`colab-interrupted/`、`training_queue/` 等の既存保存物は
作成時のmanifestと読取経路を保持する。新規run開始時に既存treeを自動移動しない。
旧Colab bundleのrequest/status/manifestとarchive digestは当時の証拠として扱う。
過去knowledgeのコマンドやhashを現行CLI名へ機械的に書き換えない。
旧archive、既存 `outputs/` の旧階層、`data/` 直下の旧配布物も作成時のpathで取得・検証する。
移行対象は上の手順で個別に扱う。
