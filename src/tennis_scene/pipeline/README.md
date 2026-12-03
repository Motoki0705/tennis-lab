# 宣言型clip pipeline

各componentは、自身のInput/Output型と必要な成果物schemaを`ComponentIO`で宣言する。
`process(input)`は組み立て済みのInputを受け取る。runnerにモデル名・配列key・カメラ選択を実装しない。

```mermaid
flowchart TD
    CLI["CLI・アプリ入口"] --> Configuration["configuration/"]
    CLI --> Orchestration["orchestration/"]
    Orchestration --> Recipes["recipes/"]
    Orchestration --> Runtime["runtime/"]
    Recipes --> Components["components/"]
    Recipes --> Assembly["input_assembly/"]
    Recipes --> Runtime
    Components --> Runtime
    Runtime --> Provenance["provenance/"]
    Runtime --> Storage["storage/"]
```

recipeが具体的なcomponent・入力組立と依存を宣言し、runtimeが共通の宣言を実行する。
runtimeは具体的なcomponent・recipe・UI・CLIから独立し、pipelineのモジュールはCLIから呼び出す。
`recipes` と `configuration` のシンボルはそれぞれの定義元モジュールからimportする。

| 場所 | 責務 |
|---|---|
| [`contracts.py`](contracts.py) | `ComponentIO`、入力portの宣言、標準component名 |
| `components/court/` | コート検出と資産、校正、コート向き、カメラ幾何・整列の実装とIO契約 |
| `components/ball/` | ボール検出、観測・注釈、2D点処理、ボール三角測量の実装とIO契約 |
| `components/people/` | 人物検出・特徴抽出・追跡・選手選別・pose・カメラ間対応・骨格三角測量の実装とIO契約 |
| `components/body/` | 身体view選択、HMR2特徴抽出、GVHMR・FastHMR・ECPose、身体復元・配置の実装とIO契約 |
| `components/events/` | `ball_events/` を使うボールイベントcomponentの実装とIO契約 |
| `components/scene/` | シーン組立・単眼PLCSの実装とIO契約 |
| `input_assembly/` | 宣言済み成果物のcamera/frame/track照合とInput構築。store全体へ自由に問い合わせない |
| [`recipes/registry.py`](recipes/registry.py) | recipe名の検証と出力パスの解決 |
| [`recipes/assets.py`](recipes/assets.py) | モデルcomponentの選択と、計画・公開・preflightが使う資産の束縛 |
| [`recipes/standard.py`](recipes/standard.py) | standard系のDAG、入力portとproducerの接続、component overrideの検証 |
| `runtime/execution_plan.py` | `ComponentNode`、複数clipの依存計画、宣言の互換性・循環検査、nodeごとのcache/load判定 |
| `runtime/runner.py` | 依存が揃ったnodeの実行・公開、clipの最終化。`ComponentRunner`は単一clipの入口 |
| `runtime/batching.py` | componentが宣言した推論単位の互換分割、有限queue、作業量の上限と書き戻し |
| `runtime/inference_runtime.py` | 内容ベースの共有キー、モデルの遅延読込・借用・最終需要後の解放、計測hook |
| `runtime/model_resources.py` | 複数componentが使うViTPose・外観encoderの共通モデル宣言 |
| [`provenance/`](provenance/) | source digestと互換manifest、成果物・外観media・固定動画観測のidentity |
| `orchestration/clip_inputs.py` | datasetのclip選択・manifest/media解決、sourceの同期・frame数検証、実行前後の入力照合 |
| `orchestration/dataset_publication.py` | dataset完成markerの再利用判定、scene契約検証、`annotation.json`の原子的公開と失敗marker |
| `storage/codec.py` | componentが宣言したOutput型をJSONと数値配列へ保存・復元。pickleや動的class importは使わない |
| `storage/clip_store.py` | clipを正本とする永続store、原子的な成果物公開、`scene.json`、メモリcache |
| `storage/scene_pointers.py` | 公開・復元時に `scene.json` と `annotation.json` を切り替え、保留中の読み込みを止める |
| `storage/scene_export.py` | 統合sceneのimmutableなexportと`scene.json`への採用 |
| `orchestration/orchestrator.py` | 共通入力部品への動画束縛、標準recipeから1clipの計画を作成・実行・最終化、実行receipt |
| `orchestration/video_batch.py` | 同じvideoの固定clip群を1計画へ束縛し、失敗を分離してclip完成直後に公開する入口 |
| `direct_annotation/` | 白紙注釈request・固定幾何参照と、scene完了・公開だけの再開 |
| `orchestration/feature_flags.py` | 無効化できる出力機能（`OPTIONAL_FEATURES`）とその依存関係 |

component名の一覧は`contracts.STANDARD_COMPONENTS`が正本で、`pipeline.yaml`の`execution`はその全てを1回ずつ持つ。
`ball_detection.method=model`が既定。`gpt_annotation`の設定・分離したreceipt・復旧・後続受入は
[一連実行のREADME](direct_annotation/README.ja.md)を正本とする。

## ボールイベントの設定

`event_detection` は `scene_assembly` のSceneResult v2を受け取り、次の版を `exports.scene` へ渡す。
シーンを生成・採用する全recipeで `event_detection.method` を明示する。
TensorRTのモデルexportではイベント方式の指定は不要。

| `event_detection.method` | 注釈ディレクトリのスキーマ | 固定manifest（DATA root相対） | 出力 |
|---|---|---|---|
| `rule` | — | — | [SceneResult v3](../README.md#sceneresult-v3) |
| `refiner` | — | — | SceneResult v3 |
| `annotation` | `meiji_event_labels.v1.schema.json` | `tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v2/manifest.json` | SceneResult v3 |
| `annotation` | `meiji_event_labels.v2.schema.json` | `tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v3/manifest.json` | [SceneResult v4](../README.md#sceneresult-v4) |

`rule` は[コート座標の規則](../ball_events/README.md)を使う。前後の速度を照合できたフレームと、短い欠測で接触位置を推定できたフレームが判定可能。
`refiner` の `checkpoint` はCHECKPOINT root相対、`checkpoint_sha256` は完全ハッシュ、`fps_tolerance` は許容差Hz。
実測59.94 fpsを許容するには `event_detection.fps_tolerance=0.06` を使う。3クラスの確率を返した全フレームが判定可能。

`annotation` は `event_detection.annotation_directory` と `event_detection.annotation_benchmark_manifest` をDATA root相対で指定する。
注釈ディレクトリに対応するスキーマを1つ置き、表の固定manifestのSHA-256、clip ID、全カメラのIDと映像SHA-256、元FPSと全フレーム数を照合する。
注釈v2はmanifestに記録された元v1注釈のSHA-256も照合する。`unlabelable` は両端を含む範囲を判定不能とする。
注釈のID・カメラ・根拠文は `payload.event_evidence` に、manifestのSHA-256は注釈の来歴に保存する。
ベンチマークがDATA root外を指すローカルリンク上にある場合は、同じ内容のmanifestをDATA root内に置いて指定する。

## 実行計画と入口

`ExecutionPlan`は`ClipExecution`の列を受け取り、
nodeを`(clip_id, node名)`で識別する。bindingsは同じclip内のproducerだけを参照し、
異なるclipに同じnode名があってもstoreと依存参照は混ざらない。clip IDとstoreの重複は拒否する。
`targets`を指定すると、その依存閉包だけを実行する。

`PlanExecutor.run()`は、実行するCPU nodeをspawnで作成したプロセスに渡す。
`InferenceComponent`の実行、cache/load判定、公開と進捗は主プロセスが担当する。
`select_ready(ready_keys) -> key`で、その時点で実行可能なnodeの選択方針を差し替えられる。
2ワーカー以上では、空き枠にCPU nodeを先に投入する。その候補内と主プロセスの候補内では、
同じclip内の残り依存鎖の長さとフレーム数の積が大きいものを優先する。同順位は
既存のモデル常駐・必要モデル数・宣言順で決める。GPU batchはその時点で処理可能なready nodeから組む。
1ワーカーでは、各CPU処理を待ってから、従来のモデル常駐・必要モデル数・宣言順で次を選ぶ。
`ComponentNode.after_components`はnode名の`/`より前で指定した、選択されたcomponent群の間に実行順の制約を置く。
全clip/cameraの対象群が完了するまで後段をreadyにせず、部分cache/loadでもモデルのpassを揃える。
この制約はartifactの入力依存・cache identityへ加えず、target閉包にも含めない。
同順位では追加で必要なモデルが少ないnodeを先に選ぶ。依存の揃わないnodeは選ばない。
cache/load判定は依存artifactが確定してから1回だけ行い、完了したnodeはoverwriteでも再実行しない。
外側から`run(targets=...)`を繰り返してschedulerを作る必要はない。
計画中のclip一覧・実行順・選択方針はidentityに加えず、componentの設定全体
（モデル種別・前処理を含む）・資産・実装・source・上流参照の既存identityを保持する。

シーンを公開するrecipeは、`ClipExecution.scene_node`に終端ノードを指定する。
`finalize_clip(clip_id)`は、そのclipの必要nodeが完了した時点で、指定ノードの`SceneResult`をexportする。
終端ノードの宣言と成果物参照が同じ`scene_result`の版を示し、`SceneResult.schema_version`も一致する場合に公開する。
`run(before_export=validate, on_clip_complete=callback)`は、完成したclipの圧縮と書き出しを
CPUワーカーに渡す。主プロセスは入力の再検証とarchiveの採用を済ませたclipから1回ずつ通知する。
`run(on_clip_complete=callback)`はnodeが完成した時点で通知する。
通知はcallbackを呼ぶ前に`completion_attempts`へ記録し、成功・失敗とエラー情報を
`completion_results[clip_id]`（`ClipCompletionResult`）へ保存する。
exportの投入中は通知を試行済みにしない。別clipの失敗で未採用のexportを回収した場合は、
同じexecutorの再開時にexportから行う。
callbackの例外はそのまま呼出し側へ伝わる。同じexecutorを再開しても、失敗したcallbackは再通知しない。
呼出し側はnode完了と公開成否を分けて読み、失敗clipの処理と独立した他clipの再開を判断する。
失敗・未処理のclipは最終化しない。モデルの共有と寿命はruntimeが管理し、runnerはready nodeのbatchを実行する。
既存の`ComponentRunner(nodes, store)`・`run(targets=...)`・`output(name)`は1clipの同じ計画へ委譲する。

単一動画入口は`prepare_clip_source`で実mediaの時間軸を検証し、入力hashを実行後・export前に照合する。
dataset入口は`select_dataset_clips`・`resolve_dataset_clip`で選択・manifestとrecordの時間軸・mediaを検証し、
同じ単一clip入口を呼ぶ。完成markerの呼出し順序と失敗継続は
[generate_dataset](../generate_dataset/README.md)を参照する。共通関数は複数clip入口からも個別に呼び出せる。

## 経路の選択

`recipe` は [`recipes/standard.py`](recipes/standard.py) のノードと依存bindingを選ぶ。省略時は `recipe=standard` を使う。FastHMRは身体復元の接続を、ECPoseは人物検出とpose特徴の接続を差し替え、他のノードは共通の宣言を使う。component overrideは選択した経路にあるノードへ適用する。

別経路では、component store、dataset publication、単体実行の出力がそれぞれ従来の保存先の `recipes/<recipe>` に入る。モデル・実装・前処理の設定は該当ノードの成果の識別に使われ、下流は依存成果のdigestを参照する。

`recipe=fasthmr` の入力、必要な資産、実行可能条件は [FastHMR](FASTHMR.md) を参照。
`recipe=ecpose` の人物検出・COCO17出力の契約と設定は [ECPose](ECPOSE.md) を参照。
[保存済み3D追跡を使う入口](../multiview_scene/README.md)は、別の入力契約で身体を再構成し、共通のruntimeとstoreを利用する。

## 横断バッチの設定

`run_video_batch`の`batching.enabled=true`で、推論componentが`batch_adapter()`を宣言したstageに横断バッチを使う。
adapterはモデルalias、推論単位の列挙、互換キー、forward、書き戻しを持つ。
推論単位の宛先はclip・camera・source frameと、該当する検出row、Ballのwindow、HMR2の人物・segmentで決まる。
同じモデル宣言を持つready nodeを複数clipから優先して開き、sourceごとに順次decodeする。
互換キーごとに有限queueを設け、満杯になったbatchと末尾を処理する。完成したcamera/clipの成果物を順次公開する。

| キー | 初期値 | 単位と制約 |
|---|---:|---|
| `batching.sizes.court` | 2 | 各cameraのframe 0。推論入力のパディング後shapeが同じ画像を組み合わせる。領域探索の候補評価は各画像の既存順で実行 |
| `batching.sizes.dino` | 2 | resize後の形状が同じ全画面入力。元の画像サイズでboxを復元 |
| `batching.sizes.vitpose` | 4 | 検出crop数。flip test有効時の実forwardは最大8行 |
| `batching.sizes.clip` | 16 | 有効な外観crop。元の検出rowにembeddingを書き戻す |
| `batching.sizes.hmr2` | 4 | 身体view選択済みcrop。cameraごとに連続decodeし、人物・segment・frameへ書き戻す |
| `batching.sizes.ball` | 1 | 固定長窓のB軸。T軸は元の1clip・1camera内で、backfill、overlap所有窓、gateと平滑化を維持 |
| `batching.max_sources` | 4 | 同時に開く推論source数。通常はcameraごと、HMR2はclipごとに数える |
| `batching.max_pending_items` | 32 | 互換キー全体でqueueに保持する推論単位数。全モデルのbatch上限以上 |
| `batching.max_working_bytes` | 3 GiB | decode作業領域、queue内の入力、前後処理、保持中のfeature/evidence、読み出すartifactとSMPL頂点を含む明示的な作業量 |
| `batching.store_cache_bytes` | 0 | 全clipのClipStoreが共有するLRUのバイト上限。0でディスクから読む |
| `batching.clips_per_pass` | null | 既定では選択した全clipを1回のruntimeで実行。整数で1passあたりのclip数を指定 |
| `batching.cpu_workers` | 4 | CPU nodeとscene export用のプロセス数。横断バッチの有効・無効にかかわらず適用 |
| `batching.triangulation_workers` | 8 | 人物の三角測量1件あたりの分割数の上限。1〜8を指定 |

CPUは1 clipあたり1件、全体でワーカー数まで投入する。GPUはCPU処理中のclipを除いた
ready nodeから最大 `max_sources` を開くので、既定では最大8 clipの処理が同時に進む。
pass内のstage barrierは、そのpassの全clipに対して適用する。
ワーカーあたりのOMP・MKL・OpenBLAS・Torchのスレッド上限は2、Torchのinter-opとOpenCVは1。
CUDAはワーカーから隠し、初期化された場合は実行を止める。
配列はstoreを使って渡し、IPCの宣言・参照・診断はメッセージあたり最大8 MiB。
親のGPU作業枠とCPU各処理にそれぞれ `max_working_bytes` を適用する。既定の予約上限は計15 GiBで、
ライブラリやネイティブの内部領域を含むRSSは計測の `ram_process_tree_rss_sampled_peak_bytes` で確認する。
これは親と子孫のRSSを同時刻に合算した値で、共有ページを含む。

人物の三角測量の分割数は、設定上限、`(実行可能な論理コア数 - 2) // cpu_workers`、
`(max_working_bytes - 256 MiB) // 1 GiB` の最小値を1以上にした値。12論理コアと既定設定では2分割。
分割数1はCPUワーカー内で同じ点処理を行う。2以上では最大その数の子をspawnし、CUDAを隠して
OMP・MKL・OpenBLASを各1スレッドに制限する。同時に三角測量が走る場合も、計算中の子は全体で
`cpu_workers × 分割数` 以下。CPUワーカーは子に区間を渡して回収する。
子ごとの1 GiBと転送・計算用の配列をそのCPUワーカーの `max_working_bytes` に計上する。

各子には全選手・全視点の連続したフレーム区間を1件ずつ渡す。区間は最大256フレームで、
UV・confidence・visibilityが4 MiBに収まるよう短くする（最小1フレーム）。4選手・4視点の
256フレームなら入力905,216バイト、出力591,872バイトにシリアライズ用のヘッダーが加わる。
カメラ行列とsolver設定は起動時に渡す。完了した区間を元のフレーム位置に書き戻す。
計測時は子の区間を一時ファイルに逐次書き、CPUワーカーを経由して親の記録へ取り込む。
CPUワーカーを中断すると区間の子を停止して回収する。LinuxではCPUワーカーが強制終了された場合も子は停止する。

ワーカーは採用済みのimmutableな依存参照を読み、componentとexportをstore内の専用一時ディレクトリに生成する。
主プロセスがclip lock内で配列またはarchiveのチェックサムと参照を確認し、同じ内容の既存成果物は
再利用する。新しい成果物のディレクトリとlive indexの更新はそれぞれatomic renameを使う。
公開を保留する経路では、主プロセスの保留indexに参照を採用する。
失敗や中断で計画を終了するときは、実行中のワーカーを停止・回収してから未採用の一時ディレクトリを削除する。
回収と進捗の最終書込中は重ねてのSIGINTを抑える。採用済みのimmutableな成果物はresumeで再利用する。
既知のclipエラーは型と診断を復元する。異常終了と未知の例外はnodeを示して実行を止める。
進捗JSONは主プロセスが原子的に更新し、実行中のCPU処理は `active_cpu_nodes` に現れる。
ワーカーの計測区間は、主プロセスと共通の単調時計（`perf_counter_ns`）で一時ファイルへ逐次書きし、
主プロセスが取り込む。IPCには計測区間の件数を返す。 [計測ファイルの仕様](../../utils/inference_recording.md)

DINOとViTPoseでは、CPUワーカー1本が開いている各sourceの次の1件を先読みする。
個別camera実行では、次の1バッチを先読みする。DINOは動画のdecode・resize・正規化、
ViTPoseは動画のdecodeと人物cropの作成を先読みする。失敗のない実行では、互換キー、バッチの形状、書き戻す順序を維持する。
ViTPoseはGPUで反転平均したFP32 heatmapを専用のCUDA streamでpinnedメモリへ転送する。
次バッチをGPUへ投入してから、前バッチの転送完了を待ってUDP decodeと書き戻しを行う。
失敗clipの行は投入済みでも破棄する。残るclipへの書き戻しはViTPoseのバッチ不変性に依存する。
転送中とdecode中を合わせて最大2バッチを保持する。8 crops・COCO17・64×48では、
pinned heatmapはモデルインスタンスあたり最大3,342,336バイト。GPU上の転送用FP32 heatmapも
2バッチ分まで同時に使う。

作業量の上限を超える場合は、その時点の要求量を示して停止する。ViTPoseはflipで増えるcropとheatmap、
Ballは固定長のrolling window、stack、heatmap、候補patch、camera単位の蓄積配列を見積もる。
DINOとViTPoseの横断バッチでは、各sourceの先読み1件と、投入済みのViTPoseの各バッチを
`batching.max_working_bytes` に計上する。
X3DではFP32のRGB・MDDと結合後の5チャネル入力の同時保持分を、forward前に窓ごとに予約する。
720×1280・T32でこの前処理は1窓あたり1,125 MiB。固定3clipの最長356 frameを4 sourceで
同時に処理すると、B=1の予約は約2.24 GiBに収まる。B=2では約3.69 GiBとなり、上限の明示指定が必要。
Body placementはclip全体のSMPL頂点と人物ごとの一時配列を考慮する。
作業量は配列の予約ベースで、モデルの重み・内部activation、OpenCV内部のbuffer、OSのfile cacheを含む
process全体のRSS/VRAMはrecorderの実測値で確認する。CUDAエラー・OOMは呼出し元へ伝播する。
batch上限・精度・対象を変更する再実行は設定で指定する。
ClipStoreはcache hitでも配列のchecksumを検証し、破損したentryを破棄してエラーを返す。

同じadapterのB=1条件は、`batching.enabled=true`に加えて
`'batching.sizes={court:1,dino:1,vitpose:1,clip:1,hmr2:1,ball:1}'`を指定する。
`batching.enabled=false`は各componentの既存バッチを使うモデル再利用条件となる。
比較時は同じ入力・重み・精度と独立したstoreを使う。GVHMRは選択済みsegment単位で実行する。
初期値でのGPU速度、充填率、品質差の受入記録は[固定3clip比較 #1757](https://github.com/Motoki0705/tennis-lab/issues/1757)で扱う。

## モデルの所有と寿命

推論を持つcomponentは`InferenceComponent`を実装し、`model_specs()`でaliasと`ModelSpec`を宣言する。
`process_with_models(inputs, models)`は`models.borrow(alias)`で借りる。宣言やcache判定ではモデルを起動しない。
通常の`process(inputs)`も、同じruntimeを1nodeの寿命で使う。componentには重みを保持しない。

`ModelSpec`はモデル種別・architecture/encoder・device・dtype・前処理/推論設定と、名前付き資産path、
生成・初期化・解放のcallbackを持つ。`key`は資産のSHA-256と設定のcanonical JSONを含み、
clip/camera IDと資産pathを含めない。同じ内容の別pathは共有でき、異なる重み・設定は共有しない。
checkpoint内のarchitectureは重み全体の内容identityにも含まれる。
手動の`ComponentNode`も、`settings.models`へ`model_identities(component.model_specs(), catalog.file_identity)`で
モデル宣言を束縛する。execute/cache判定前に実際の宣言と照合し、未束縛・差し替えを拒否する。
この照合は束縛済みdigestを使い、checkpointを読み直さない。明示loadは保存済みの契約・identityを照合する。
`standard_definition(overrides=...)`とorchestratorの`components`は、選択したcomponentの実ModelSpecを
nodeと完成markerの`component_overrides`へ含める。モデル宣言がない差し替えは、処理設定を返す
`cache_identity() -> Mapping`が必要となる。モデル以外の追加設定もこのmethodで宣言する。
クラス名だけの差し替え・未知のnode名は拒否し、標準componentへ置き換えない。
runtimeはnodeの成果物settingsに`file_identity`で束縛したSHAを`expected_assets`として受け取り、
初回借用時もそのSHAと照合する。宣言済み資産の置換・欠落は公開前に停止する。
開始した計画内でキーを固定し、借用時・初期化直後の資産変更も停止する。
Courtはcheckpoint metadataをCPUで読み、同じresolverで解決した外部DINOv3 backboneとrepository内の
全Python source（相対名と内容SHA）を共有キーと成果物settingsの`external_assets`に含める。
通常clipの完成markerを照合するpublication identityにも同じCourt資産を含め、外部資産の変更を再利用で見逃さない。
cache/loadでも資産の宣言・metadata検証は行うが、推論モデルは構築しない。
同じ`CourtKPConfig`で構築するnode/clipは`asset_catalog`でmetadataと内容digestを共有する。
checkpointのCPU metadata読込と全量hashは同じ資産につき各1回。statの変更でcacheを無効にし、
metadata読込中の変更も拒否する。新しいconfig（`dataclasses.replace`を含む）は新しいcatalogを作る。
全推論nodeの成果物settingsと完成markerは、標準のcomponent構築と同じ`ModelSpec`から有効な
device・dtype・architecture・推論設定・資産を列挙する。標準poseはtrackingのevidenceとその依存identityを使う。
Court成果物の来歴は各nodeの束縛から記録する。
人物検出は外部DINOのPython sourceと、指定されている場合はDINO native extensionの内容も含める。
未指定のextensionは実ローダーが明示的に停止し、宣言後のextension選択変更も初期化前に拒否する。
外観encoderのfactoryには宣言・SHA照合に使ったcheckpoint pathをそのまま渡す。
外観DINOv3も外部Python実装の内容をキーに含める。実hub loaderはimport済み`dinov3` namespaceの
実装identityをprocess内で固定し、安全に切り替えられない別実装や未管理の事前importは明示拒否する。
実装を切り替えるときは新しいprocessを使う。同内容の別pathは共有できる。
hubからimportした`dinov3.*`の`__file__`も宣言inventoryと照合する。外部package・外部子module・出自不明を拒否し、
失敗したimportを同じprocessで再試行しない。既存namespaceを別repositoryから再loadする場合も、読込元が異なれば
新しいprocessが必要となる。同内容のモデルをruntime内で共有する内容キーの契約は変わらない。
人物検出DINOも、models/utilのimportとbuild後に同じ出自検査を行う。
repository配下のsymlink（ディレクトリ・循環・切れたリンクを含む）は、Python import対象の全列挙を保証できないため生成前に拒否する。
dataset入口は完成marker identityの資産スナップショットを保持し、計画の各nodeが同じ内容を
束縛していることを実行前に照合する。identity取得から計画作成までのcheckpoint置換も停止する。
単一入口と一括入口は共通の最終化で、入力・共有court（driftを含む）・共有court_side・資産を
export直前に再検証する。既存exportは記録済みchecksumと再構成結果を照合してから採用し、
同じ世代の作成・検証・index更新をclip lockで直列化する。
既知の制限: 実行中にPython sourceを追加・書換する運用は対象外。実行中の資産は固定する。
順序選択の未常駐モデルの宣言は、種類・設定・資産pathだけで必要数を見積もり、資産を要求しない。
初回借用と、常駐モデルに対する同条件の残り需要を調べる段階で内容キーを解決する。
分岐により借用されない任意モデルの資産が無くても、cache/loadや他モデルの処理を妨げない。
実際に借用する場合の資産欠落は停止し、別モデルへ置き換えない。

`PlanExecutor.run()`は今回のtargetsの未完了nodeにruntimeを1つ作る。
最初の借用で初期化し、そのキーを宣言する最後のnodeが完了した直後に解放する。
cache hitのnodeも需要を消費するが借用しない。明示的な`load` nodeには最初からモデル需要がない。
全cache hit・全loadならモデルの生成・初期化・解放イベントは0となる。
例外・KeyboardInterrupt・公開失敗でもcontext終了時に残るモデルを解放する。
原因例外・抑制されたcontext・例外groupを含む失敗tracebackの完了済みframeからlocal参照を除去する。
計測hookの`__exit__`が例外を抑制しても、factory・initialize・release・cleanupの失敗は外側へ伝播する。
モデル操作とhookの双方が失敗した場合は例外groupへ保持する。
例外の構造とstack位置は診断用に保持する。成果物の`store.publish`・active参照更新・成功statusは
nodeの解放・hook完了後に行う。解放失敗では旧active参照を保持し、新しいexecutorでも失敗出力をcache hitしない。

共有対象はCourt、DINO、Ball、ViTPose、CLIP（追跡・選別の画像推論経路・人物対応）、HMR2、GVHMR、
身体配置のSMPL-X/変換行列/関節・root regressor。tracker・AFLink・時系列入力は共有モデルへ混ぜない。
人物特徴はViTPoseとCLIPの別nodeで推論し、追跡と標準選別・pose出力は保存特徴だけをCPUで読む。
HMR2画像特徴とGVHMRも別nodeで処理し、HMR2の最終需要の後に解放してからGVHMRの時系列推論へ進める。
依存に従ってモデルの段階をまとめ、全モデルを常時GPUへ載せない。
途中targetsで`run()`を分けるとcontextごとに解放し、次の実行で必要なモデルは新しいpassとして読み込む。
単独の`execute(key)`も1nodeで寿命を閉じる。処理済みartifactは再計算しない。

計測は任意の`model_event(action, model, *, weights, device, dtype, instance)` context-manager hookへ渡す。
`PlanExecutor`・`ComponentRunner`・`TennisSceneOrchestrator`（`from_config` / `from_runtime_config`を含む）の
`model_event=`から指定でき、実際の生成/初期化と解放だけを囲む。借用回数をload回数として数えない。
hook失敗時も後始末を実行し、エラーは呼出し側へ返す。
C1のrecorder統合時はその`model_event`を渡し、管理下のモデルで下位の`model_action`/`model_release`と
二重計数しないよう、runtime境界を記録の所有者にする。


## 処理単位

`court_detection`・`person_detection`・`person_pose_features`・`person_appearance_features`・`person_tracking`・`player_selection`・`pose_estimation`・`ball_detection`はcameraごとに独立する。
既定の `court_kp.mode=clip` では、`court_detection`は各cameraのframe 0だけをKP＋LINE共同推定し、`court_observations` schema v2で保存する。
明示的な `video_shared` は[動画共有コート成果物](video_court/README.ja.md)をbuild/loadし、同じvideo・cameraの共通Hとdrift診断をschema v3で入力する。
`court_calibration`はこの1frameから初期校正・ROIを作り、固定cameraのコート座標を全frameへ明示的にbroadcastする。
`observed_frame_indices=[0]`と`temporal_policy`を保存し、他frameでモデルを実行したとは扱わない。
人物検出は校正成否に依存せず全画面で実行する。未校正cameraの選手選別は理由付きの空結果を保存する。

```text
動画 → court_detection → court_calibration
動画 → person_detection → person_pose_features → person_appearance_features
検出＋保存pose・appearance → person_tracking
track＋court → player_selection → pose_estimation
動画 → ball_detection → ball_points
ball_points＋court または player_selection＋court → court_side
選別group＋court＋side（＋動画のcrop） → player_association
人物対応＋side＋2D観測 → camera_alignment
人物観測＋camera → player_triangulation
ball_points＋camera → ball_triangulation
人物対応＋2D観測＋camera → body_view_selection → hmr2_features → gvhmr
GVHMRパラメータ＋3D関節 → body_placement → scene_assembly → event_detection
```

既定の人物検出は **COCO DINO の全画面、score ≥ 0.30、入力800/1333**（#964の2026-09-30判断）。
ROI gateを置かず、選手以外も2D候補として保存する。#937は
`people_models.dino_checkpoint=player_detection/chat-player-v1-e8-best-pr937.pth`を明示した場合に使用できる。
指定重みが無い・DINO形式でない場合は停止し、別の重みを選び直さない。
`person_detections` v2のcheckpoint hash・全画面scopeがartifact identityと下流の依存参照を変える。
旧ROI検出・pose・文脈を新しい経路の成果物として再利用できない。

### 人物モデルの選択

`people_models.detector` は `dino` / `rfdetr-l`、`people_models.pose` は
`vitpose-h` / `rtmpose-x` を独立に選びます。既定は DINO Swin-L と ViTPose-H の PyTorch FP32 です。
RF-DETR-L の PyTorch FP16 は CUDA autocast、RTMPose-X の PyTorch FP16 は FP16 の重みと入力を使います。
導入手順は [submodules README](../../submodules/README.md#rf-detr-l-と-rtmpose-x-の重みの取得) を参照してください。

```yaml
people_models:
  detector: rfdetr-l
  pose: rtmpose-x
  runtime:
    rfdetr_l:
      confidence: 0.30
      backend: tensorrt
      precision: fp16
      batch_size: 1
      engines: [tensorrt/rfdetr-l/704x704/b1]
    rtmpose_x:
      flip_test: true
      backend: tensorrt
      precision: fp16
      batch_size: 8
      engines: [tensorrt/rtmpose-x/384x288/b1-16]
```

RF-DETR-L は全画面を 704×704 に変換し、全 query/class の上位300組から COCO person
の box を元画素へ戻します。`runtime.rfdetr_l.confidence` の初期値は DINO と同じ 0.30 です。
固定ベンチマークの TRT16 で 0.25 から 0.30 に上げると 50,862 box 中 2,917 box が外れ、
選手の疑似 GT に対する Recall@IoU 0.50 は 96.81% から 96.66% になりました。
設定値と score の意味はモデル識別に保存します。 [棚卸しと再採点](https://github.com/Motoki0705/tennis-lab/issues/2664#issuecomment-7195383283)

RTMPose-X は元の矩形 box に 1.25 の余白を適用し、384×288 の affine crop を作ります。
Halpe26 の先頭17点を COCO17 として返します。flip 有効時は元画像と反転画像を別々に forward し、
左右を戻して SimCC logits を FP32 で平均します。関節 confidence は x/y の小さいほうの
ピーク値で、成果識別に `raw_simcc_peak` を保存します。ピークが非正の場合は座標を
`(-1,-1)` とし、生の score を保持します。固定26,276 box での TRT16 のスコア範囲は
RTMPose-X 0.00983–1.08398、ViTPose-H 0.00422–1.04492 でした。

| 利用箇所 | 検出 score・関節 confidence の用途 |
|---|---|
| 重複 box 統合 | 任意の IoU ≥ 0.8 の統合で score 降順、同点は元行順。#1739 の全検出行を使う場合は統合を無効にする。 |
| StrongSORT++・CLIP | Kalman 更新は基準ノイズを `1 − score` 倍。pose 距離は両側が 0.30 以上の共通4関節を要求し、各対の小さい confidence で重み付けする。CLIP は画像 crop を使い、AFLink/GSI の補間を実観測と区別する。 |
| 選手選別・カメラ間対応 | 足元、滞在時間、CLIP を使用する。score の影響は検出・追跡を経由する。 |
| 観測 mask・校正 | 既定は実検出かつ画面内で confidence ≥ 0.15。人物による校正の検証は ≥ 0.30。 |
| 標準三角測量・身体配置 | 0.30 以上の観測を使い、group 化で `[0,1]` に収めた score を DLT と残差に使う。身体配置は inlier の score と再投影誤差で重み付けする。 |
| #1739 の3D候補・追跡・選別 | レイに 0.25、強い観測に 0.55 を使う。後者の通過率は RTMPose-X 80.44%、ViTPose-H 88.02%。3D追跡と選別は幾何・時間と3D候補スコアを使う。 |
| 代表 view・GVHMR | coverage と平均 confidence で view を選ぶ。GVHMR の `> 0.50` を通る関節は RTMPose-X 86.53%、ViTPose-H 91.21%。 |
| SceneResult・可視化・SLCS | `human_kp_vis` はマスク済み confidence。可視化は主に 0.15。SLCS は視点・関節平均 0.30 を既定の閾値とし、同平均をラベル重みに使う。 |

### 人物特徴の保存とCPU追跡

単一clip入口と一括入口は同じ`standard_definition`から、cameraごとに次のnodeを作る。

| node / schema | version | 数値配列と契約 |
|---|---|---|
| `person_pose_features/<camera>` / `person_pose_features` | 2 | `frame_offsets` int64 (T+1)、`source_rows` int64 (N)、`keypoints` float32 (N,17,3)、`model_identity`・`preprocessing_identity`。元画素x/yと加工しないheatmap peak |
| `person_appearance_features/<camera>` / `person_appearance_features` | 4 | 同じoffset/row、`embeddings` float32 (N,1280)、`appearance_valid` bool (N)、CLIP encoder名・`encoder_identity`・`preprocessing_identity`。再利用が有効なら検出のあるframeのデコード済みBGR画像のSHA-256を`frame_sha256` uint8 (T,32)に記録する。無効cropはzero＋false |
| `person_tracking/<camera>` / `person_tracks` | 7 | 検出v2・pose特徴v2・外観特徴v4のcamera・全frame offset・元row・期待するモデル/前処理identityを照合し、CPUでStrongSORT++/AFLink/GSIを実行 |
| `player_selection/<camera>` / `selected_player_tracks` | 3 | 保存した追跡特徴の選別とgroup軸への対応付け |
| `pose_estimation/<camera>` / `person_poses` | 2 | 選別groupの実観測poseを再利用。標準経路で再推論しない |

appearanceの入力は検出だけで、標準CLIPへpose promptは渡さない。外観だけのtargetはViTPoseを要求しない。
`after_components`で、選択された全camera/clipの人物検出→pose→CLIPを順に処理する。
ViTPoseとCLIPはruntimeの別passで借り、それぞれ最終需要後に解放する。部分cacheからの再開でも順序を保つ。
両特徴の`cache_identity()`は各moduleが使う前処理だけを含み、override時と完成markerにも反映する。
load/importの採用時は、宣言したModelSpec（重みの内容・精度・設定）と前処理を保存metadataへ照合する。
CPU追跡も同じ照合をAFLink/StrongSORTの開始前に行い、不一致や不明な入力は拒否する。
`execution.person_pose_features`・`execution.person_appearance_features`は他nodeと同じexecute/load契約。
追跡・選別・poseの旧schemaは新しいidentityとして読み替えず、executeで再生成し、loadは不一致で停止する。
特徴のsource・重み・前処理・batch上限・dtype・実装identityと上流artifact参照は既存storeに保持する。

ViTPoseは従来のsquare box/enlarge、半解像度のcrop、設定済みflip_testを保持し、設定されたforward精度を共通ModelSpecから受け取る。保存するkeypointとconfidenceは常にfloat32。
複数frameのcropを`people_models.runtime.vitpose.batch_size`まで集約する。
appearanceは従来のrounded/clipped box、RGB crop、画像対角に応じた最低高さを保持し、
`FeatureConfig.appearance_batch_size`（既定64）まで複数frameを集約する。
`features.py`のcrop準備・batch推論・元rowへのscatterは共通で、既存の1frame `FeatureExtractor`も使う。
動画は各passで順次decodeし、RGB/crop全体を保持しない。空frame・端数batch・空の末尾も保ち、
各cameraの数値特徴をnode完了時に直ちに原子的に保存する。clip/cameraをまたぐcrop batchは扱わない。

`backend=pytorch` の `people_models.runtime.dino_detector.precision` と `people_models.runtime.vitpose.precision` に
`fp32`（既定）、`bf16`、`fp16` を個別に指定できる。半精度はモデルforwardのautocastで選び、
ViTPoseのheatmap復号とDINOのscore・box復号はFP32で行う。DINOの変形可能アテンションは
CUDA拡張の入力dtypeに合わせて、混合精度条件でもブロック全体をFP32で実行する。
CUDAのBF16にはネイティブ対応GPUが必要で、ViTPoseのBF16はCPUでも利用できる。
BF16・FP16と `people_models.runtime.vitpose.flip_test` は各段のartifact identityに反映される。
既定と明示のFP32は同じ設定identityを使う。
`fp32_cache_compatibility.json` に記録したソース差分の全ファイルが一致する場合は、その差分を
旧版のハッシュで表す。C3のモデルruntimeと追跡schemaの変更を含む現行構成では、この精度変更だけの
互換条件は成立しない。旧schemaの成果物は再生成する。ほかのソース、入力、重み、設定、上流参照の変更もidentityに反映される。

標準追跡は`person_tracking.method=strongsort_pp_pose`だけを受け付ける。StrongSORT++＋pose/CLIPのrun 10固定profileを
productionと#935用の[共通入口](../../tasks/person_tracking/README.md)で処理する。
`person_tracks` v7は元検出box/row・pose・CLIPを持ち、AFLinkで結んだ元IDも保存する。
CLIP evidenceには`ModelBorrower.identity()`で得た内容SHA・設定を含むencoder identityも保存し、regroupで保持する。
GSIの`reconstruction.boxes/interpolated`は別配列で、`observed`は実検出のみ。
選別・人物対応・pose出力はsynthetic boxを観測へ入れない。旧方式はtaskの比較benchmarkで使用する。
重み・方式・特徴契約のエラーは停止し、別方式へ戻さない。
追跡の進捗は`person_tracking/<camera ID>`ごとに、空検出を含む処理済みframe数と総数を表示する。
端末では1本のbar、リダイレクト時は開始・最大30秒に1回の途中経過・最後の実数を出す。
この数は保存特徴のframe単位のCPU処理を表し、その後のAFLink/GSI処理の完了を意味しない。
Pythonからの呼び出しでは`PersonTrackingModule(..., show_progress=False)`で表示を抑制できる。

`person_tracking.aflink_checkpoint`はcheckpoint root相対の`person_tracking/AFLink_epoch20.pth`。
公開重みをcheckpoint root内へ配置し、この設定でroot相対の場所を明示する。
共通PathResolverに従い、絶対パスやroot外へのsymlinkは受け付けない。hashはAFLink readerが検証する。
**AFLink重みの利用条件は未確認**で、当面使用するユーザー判断と後日の再学習判断は
[出自/制約の正本](../../tasks/person_tracking/strongsort_NOTICE.md)を参照。

`people_models.merge_duplicate_person_boxes=false`が既定。trueでは検出直後、追跡/特徴生成前に
IoU>=.8をgreedyに統合する。高scoreを残し、同点は元row順。boxを平均せず、推移的な連結もしない。
v2の`source_rows`は間引き前のclip/camera通番、`duplicate_merges`はframe・keep/drop row・両score・IoU。
旧検出v1/追跡v4/選別v1はloadせず再生成する。cache identityには統合設定と各重みを含める。

`player_selection` は校正z=0の足元から選手候補を選ぶ。固定規則の正本は
[`court_linking.py`](../../tasks/person_tracking/court_linking.py)のdocstringと`LinkingConfig`。
連結後のdistinct core滞在で選別し、`person_observations.max_tracks_per_camera`は最後のgroup上限だけに使う。
シングルスとダブルスのどちらもコアは `|x| ≤ 5.485 m`、`|y| ≤ 16.885 m`。必要滞在はクリップの25%。
選別領域とチェーンごとの滞在フレーム数・選別理由は `diagnostics.linking` に保存する。
対応付けで求める人数は `player_association.players_per_side=1`（シングルス）または
`player_association.players_per_side=2`（ダブルス）で指定する。
CLIP-ReIDは既定on。欠測は明記し、encoder/重みエラーを幾何だけの成功に変えない。
`selected_player_tracks` v3の`selected`は元track軸の全実観測を保持し、領域外・無効足元を削らない。
追跡特徴は選別側のencoder名とモデルidentityが一致するときだけ再利用する。不一致・identity不明なら
設定した選別encoderで明示的に再計算し、appearance診断へsourceと理由を記録する。
旧person_tracks v5/v6・pose特徴v1・外観特徴v1〜v3・selected_player_tracks v2はexecuteで再生成する。galleryでは旧形式も表示できる。
元boxは参照先`person_tracks`に保存され、`raw_track_ids`で対応する。
poseと既存v3人物対応へ渡す`tracks`は1 group/frameの時系列で、handoff重複だけを小さい元ID優先でまとめる。
`origin_rows`と連結診断に出自を保存する。group IDとraw tracker IDを混同しない。
追跡前のViTPose/CLIPを元rowでgroup軸へ移し替える。欠落を実観測として補間しない。

`player_association`（`components/people/identity.py`、`person_identities` schema version 3）は
[src/tasks/player_association](../../tasks/player_association/README.md)の対応付けを、校正済みcameraのtrackのboxと
`court_side`が決めたsideに適用する。方式のパラメータはtaskの採用済みdefault YAMLを読み、
シングルス/ダブルスは`player_association.players_per_side`で明示する。CLIPの重みを資産identityに含める。
`player_association.reuse_clip_embeddings`は既定の`false`で全sampleを再推論し、`true`で保存特徴の再利用を有効にする。
`true`では通常のsampling後に元検出row・box・画像・encoder・前処理を照合し、一致した個別embeddingを読む。
`true`に切り替えた初回は画像SHA-256を含む外観特徴を生成する。
照合できないsampleはカメラ内で最大64cropずつ同じCLIP runtimeで推論する。方針はcache identityに含まれ、
`diagnostics.appearance`に再利用数・再推論数とtrackごとのframe・理由が残る。
C9を有効にした場合は、実際に選ばれた動画デコードbackend・captureの設定とcropの環境を、外観特徴・人物対応の
cacheおよびclipの完成markerに記録する。推論時に開き直した動画も照合する。条件の異なる成果物はexecuteで再生成し、
loadは不一致で停止する。古い完成markerから再生成するときは`overwrite=true`を指定する。
比較用の旧尺度・別encoderはtaskの比較APIから使用する。
player IDはframeごとで（`player_ids` (V, D, T)）、1本のtrackがID switchの前後で別の人物を持てる。
決まらないclipは`ReconstructionUnavailable`（reason `player_association_<停止理由>`、全scoreと途中の決定）で停止する。

`court_side`は[src/tasks/court_side](../../tasks/court_side/README.md)の仮説検定を、校正済みcameraと選択した証拠の
~30fps格子に適用する（schema version 3）。成果物は採用したhalf-turn、全仮説のcost/support/使用frame数、marginを持つ。
既定のclipモードで決まらない場合は`ReconstructionUnavailable`（reason `court_side_<停止理由>`、仮説ごとの証跡）で停止する。
固定カメラでは[動画共有のcourt side](video_court_side/README.ja.md)を選べる。全clipの有効frameで一度判定し、単独判定が矛盾するclipを失敗、単独未決を既定でwarningにする。
選手だけの再構成は `court_side.evidence=player` と [ボール関連段の無効化](../../tasks/court_side/README.md#プレーヤーから判定する) を指定する。
`camera_alignment` は決まったsideを1仮説として、計画内の人物・ball観測で絶対的な整合性を再検証する。

`body_view_selection`は人物ごとに観測frame数、平均信頼度、camera ID順で1viewを選び、実行区間を成果物化する。
`hmr2_features`は選択済みの人物cropからHMR2画像特徴を生成する（`hmr2_features` schema v1）。
成果物はclip ID、人物ID、camera ID、source動画のSHA-256、選択順のsegment番号、
segment内のsource frame番号とfloat32 `(L,1024)`特徴を保持する。sourceの動画path・サイズ・frame範囲と
選択結果を推論前に照合し、人物やsegmentをまたいで時系列を連結しない。
crop前処理・batch上限・重みは従来と同じHMR2 wrapperを使い、clipをまたぐbatch化は行わない。

`gvhmr`は`body_view_selection`と保存済み`hmr2_features`を受け取り、clip・人物・camera・source動画・
segment・frameの対応をモデル起動前に検証する。特徴の欠損・不一致を画像からの再推論で補わない。
既存のsegment単位で時系列推論し、`body_parameters` schema v2を保存する。
`body_placement`もv2を要求する。旧v1はexecuteで再生成し、loadではschema不一致として停止する。
SMPLのmesh/COCO17変換と位置・yaw・scaleの配置は`body_placement`が担当する。
`execution.hmr2_features=execute|load`は他nodeと同じcache・依存照合に従い、
単一clipと複数clip計画は共通の`standard_definition`・assembler・runtimeを使う。
HMR2・GVHMR・body geometry資産は各段階の最終需要まで共有し、人物ごとには読み直さない。
`gvhmr`の段階barrierは、要求対象の全clipの`hmr2_features`完了後に時系列推論を開始する。
保存特徴のあるclipと未計算のclipが混在する再開でも、HMR2の解放をGVHMRの読込より先に行う。
この順序制約はclipをまたぐartifact依存には含めず、部分targetでは選択していないclipを実行しない。
両推論nodeのModelSpecは共通のcomponent生成表から成果物settingsと完成markerへ束縛する。
HMR2特徴とGVHMRは既定でFP32を使い、DINO・ViTPoseとは別に推論バックエンドを指定する。
身体配置はFP32を使う。
上流の精度変更は依存artifactのidentityを通じて身体段のcacheへ反映する。

## TensorRT FP16

人物検出、2D pose、CLIP-ReID ViT-B/16、HMR2、GVHMR SIGA24 の TensorRT FP16 を個別に選択できます。
既定のバックエンドはPyTorch FP32です。TensorRTの任意依存はLinux x86-64とCUDA 13用です。

```bash
uv sync --locked --extra tensorrt
```

各設定は `people_models.runtime` にあります。TensorRTを使うモデルに
`backend=tensorrt`、`precision=fp16`、`engines`、`batch_size` を指定します。
`engines` は `paths.artifact_root`（既定 `outputs`）相対のディレクトリ一覧です。

| 設定キー | `batch_size` の単位 | エンジンの入力 |
|---|---|---|
| `vitpose` | pose crop | 256×192。flip有効時の入力はcrop数の2倍 |
| `dino_detector` | 同じresize後shapeのフレーム | H×Wごとに1ディレクトリ。MSDAは標準GridSample |
| `rfdetr_l` | 全画面フレーム | 704×704。バッチ1から上限まで各サイズの固定エンジンを登録 |
| `rtmpose_x` | pose crop | 384×288。flip を有効にしても入力 profile のバッチ軸は元crop数 |
| `clip_reid` | RGBの人物crop | 256×128。追跡特徴と人物対応のCLIP-ReIDで共用 |
| `hmr2` | 身体viewのcrop | 256×256 |
| `gvhmr` | 同じ長さの人物系列 | 人数・系列長はprofileの範囲。復号・静止カメラ補正・IKはFP32 |

TensorRTを選んだモデルの `batch_size` は単一clipと横断バッチで共通です。
横断バッチを有効にしたとき、RF-DETR-L と RTMPose-X には各モデルの `batch_size` が適用され、
既定モデルの PyTorch 実行には `batching.sizes` が適用されます。
各バッチの端数を処理します。GVHMRは連続する同じ長さの人物系列をまとめ、人物ごとに復号します。
5モデルを同時に使った評価時の `batch_size`、必要なprofile、メモリ実測は[全クリップ評価](../../../knowledge/runs/run-i2363-trt-player-video/README.md#バッチサイズの根拠)に記録しています。

### DINO GridSampleの単体精度

DINOのTensorRT FP16は明示設定で選択でき、既定はPyTorch FP32です。
固定64画像の実測ではIoU P05が0.93056、score差P95が0.01724で、
単体基準のIoU P05 ≥ 0.98、score差P95 ≤ 0.01をともに満たしていません。
常設化前のPhase 1でもIoU P05は0.93252、score差P95は0.01726で、同じ2項目が基準外でした。
採用は全クリップE2Eで判断します。
[実測記録](../../../knowledge/nodes/tennis_scene/000081-run-i2362-tensorrt-pipeline.md)・
[全クリップE2E #2363](https://github.com/Motoki0705/tennis-lab/issues/2363)

### エンジンの作成と配置

保存規約は `outputs/tensorrt/<model>/<shape>/<build-tag>/` です。
`<model>` は `vitpose`、`dino`、`rfdetr-l`、`rtmpose-x`、`clip`、`hmr2`、`gvhmr` のいずれかです。
`<shape>` は前処理後のH×W、GVHMRでは系列長のmin・opt・maxを表します。
ビルドごとに新しいタグを使います。

```bash
bundle=outputs/tensorrt/vitpose/256x192/example-b2
.venv/bin/python -m src.tennis_scene.scripts.tensorrt export vitpose "$bundle"
.venv/bin/python -m src.tennis_scene.scripts.tensorrt build "$bundle" --opt-batch 2 --max-batch 2
```

新しい人物モデルの変換は次のとおりです。RF-DETR-L の export には `rfdetr` extra もインストールします。
設定で (N > 1) のバッチを使う場合は、RF-DETR-L の `export` に
`--override people_models.runtime.rfdetr_l.batch_size=N` を渡し、同じ値を `build` の opt/max に渡します。
端数も同じ方式で実行できるよう 1 から上限までのエンジンを登録します。

```bash
rf=outputs/tensorrt/rfdetr-l/704x704/b1
rtm=outputs/tensorrt/rtmpose-x/384x288/b1-16
.venv/bin/python -m src.tennis_scene.scripts.tensorrt export rfdetr-l "$rf"
.venv/bin/python -m src.tennis_scene.scripts.tensorrt build "$rf" --opt-batch 1 --max-batch 1 --workspace-mib 2048
.venv/bin/python -m src.tennis_scene.scripts.tensorrt export rtmpose-x "$rtm"
.venv/bin/python -m src.tennis_scene.scripts.tensorrt build "$rtm" --opt-batch 8 --max-batch 16 --workspace-mib 1536
```

RF-DETR-L の plan は FP32 bindings の型付き FP16、RTMPose-X の plan は FP16 bindings の型付き FP16 です。
エンジンは実行する GPU に合わせて作成します。

保存先はworktreeルートからの相対パス、または絶対パスで指定します。
ローカルの変換・ビルドは[共有training queue](../../../.agents/skills/training-queue/SKILL.md)で実行します。
exportはcheckpointやViTPose headの設定を `pipeline.yaml` から読みます。
個別設定は `--override KEY=VALUE` で渡し、DINOにはresize後の `--image-size HEIGHT WIDTH` を指定します。
GVHMRのbuildには `--frames MIN OPT MAX` が必要です。長さのprofileに加えて
`--opt-batch` と `--max-batch` で人数を指定します。
新しいONNX exportはattention maskを `scores + Where(mask, -32768, 0)` に書き換えます。
加算mask導入前のB=1 planは、元の設定とprofileを照合したうえでB=1の実行に使えます。
新しいplanを検証する場合は `export gvhmr` に `--keep-mask-reference` を追加し、
build後に次を実行します。ONNX Runtimeで書換え前後の全出力をバイト比較し、
TensorRTでprofile境界とL=177（範囲内の場合）の有限性・層精度を調べます。
`--progress` で実行receiptに含まれる全shapeを追加できます。

```bash
.venv/bin/python -m src.tennis_scene.scripts.qualify_gvhmr_tensorrt "$bundle" outputs/gvhmr-qualification.json
```

動的 profile の画像モデルは最小バッチ1です。profile内のバッチサイズは設定だけで変更できます。

```yaml
people_models:
  runtime:
    vitpose:
      backend: tensorrt
      precision: fp16
      batch_size: 2
      engines:
      - tensorrt/vitpose/256x192/example-b2
```

`export.json` は重み・外部実装、精度、`model.onnx` と外部重みのSHA-256、入出力shapeと型を固定します。
`engine.json` はそのexport、`engine.plan` のSHA-256、TensorRT版、GPU名・compute capabilityと
各入力のmin/opt/maxを固定します。実行前にこれらを照合し、ロード後にplanのbindingsとprofileを再確認します。
ファイル欠落、識別不一致、未登録shape、profile範囲外のバッチや系列長はエラーになります。
バックエンド・精度・バッチサイズ・エンジンの識別は `ModelSpec` とcomponent・publicationのidentityに含まれます。
既定のFP32では、バッチ化・計測の `batched_tensorrt_fp32_cache_compatibility.json`、初回導入の
`tensorrt_fp32_cache_compatibility.json` の順に照合します。各manifestの変更ファイルがすべて一致した場合に、
その変更を導入前のソースハッシュで表します。

## ball検出証拠

`ball_detection` は `ball_detections` schema v2を保存する。
`BallDetectionOutput.uv_px/confidence/observed` は従来どおり閾値・trajectory gate後の単一観測。
`evidence: BallHeatmapEvidence` はgate前の
[taskのheatmap・候補・局所patch](../../tasks/ball_detection/README.md#検出証拠の出力契約)を
全source frameに対して持つ。`candidate_uv_px` はsource動画の画素座標
（taskのgrid正規化座標にsourceのW−1/H−1を掛ける）。
native格子の解像度は `heatmaps.shape[-2:]`、元動画サイズは `source_size_wh` が正本。

重複窓は `overlap_aggregation` で単一点と**全証拠を同じ窓から**採用し、
`selected_window_start/selected_time_index` に出自を保存する。
最大scoreが同点なら後の窓を採用する。短いclipで入力末尾を反復した場合も、
出力は元frameを1度だけ持つ。strideが窓より長い、またはdropした末尾などで全frameを
覆えない設定は停止し、未処理のframeを負例や空heatmapとして埋めない。

`nearest_window_centre_then_earlier_start`は中心距離が最小の窓、
同点なら早い開始位置を採用する明示的なpolicy。このpolicyは`tail_policy=backfill`を要求し、
短clipのRGB反復を拒否する。標準sceneはこの中心距離policyを使用する。

モデル実行では `evidence` は必須。注釈importと無効な検出器は `None` を明示し、
`score_semantics` で区別する。
下流のside・幾何・三角測量は、観測maskを保持する `ball_points` を使う。

保存v3注釈と固定幾何を使う別経路は[保存済み入力](imports/README.ja.md)を参照する。
taskの位置利用可・直接観測を分離した専用schemaを使用し、通常モデル経路の観測限定契約を維持する。
v1 artifactの自動補完は行わず、executeで再生成、loadはschema不一致で停止する。

## X3D/CSN＋DPT T32の明示選択

`ball_detection.model_type` は必須で、既定は `conv_next_unet`。
`pipeline_x3d_dpt.yaml` は共通事前学習10kのX3D/CSN＋DPTを選ぶoverride。
`pipeline.yaml` の既定checkpointは変わらない。
学習時validationとの履歴一致は、人間が現状の証拠で受入れ（2026-11-16）。
固定した104frame中BF16の5frameが事前許容差を超えた数値は維持している。
判断の出典・実動画比較・残件は[受入記録](../../../knowledge/nodes/tennis_scene/000043-run-scene-x3d-dpt-20261116.md)を参照。

元のweights-only artifactはRGB/MDD契約とTを持つが解像度を保存していない。
scene用artifactは、固定validation manifestの全clipが720×1280であることを確認して
`scene_input_contract` を付加したものを使う。モデルstateは元checkpointと厳密一致する。
取得・SHA照合・metadata追加・validation閾値再計算の再現手順:

```bash
# Driveから取得した完了snapshotをoutputs/の同じ相対pathへ置いてから実行する。
PYTHONPATH=. .venv/bin/python knowledge/runs/run-scene-x3d-dpt-20261116/prepare.py \
  --snapshot outputs/ball_detection/train/capacity_scaling/s42-20261103-main/common-dpt-T32/completed-00010000-dc030faf \
  --checkpoint ckpt/ball_detection/x3d-csn-dpt-T32-common-u10000-scene.pt \
  --report outputs/tennis_scene/evaluate/x3d-dpt/export-calibration.json

# GPU実行は共有training queueへ登録する。動画はDATA root相対。
.venv/bin/python -m src.tennis_scene.scripts.run_pipeline --config-name pipeline_x3d_dpt \
  'video_paths=[match/cam0.mp4,match/cam1.mp4,match/cam2.mp4]' \
  event_detection.method=rule \
  'camera_ids=[cam0,cam1,cam2]'
```

uint8 RGBをOpenCVのlinear補間で720×1280へresizeし、各T32窓のmodel I/O境界で
RGB＋MDDの5chをFP32で作る。ImageNet正規化は加えず、各窓先頭のMDDだけを0にする。
stride16・実frameの末尾backfill・中心距離最小（同点は早い窓）を固定し、短いclipの反復padは拒否する。
窓batchの形は既存と同じ `(B,T,C,H,W)`、dtypeはuint8。
precisionは明示のbf16、batch_sizeは1、`compile_mode=default`で学習時のvalidationに合わせる。
初回はcompileの準備時間を含む。fp32・`compile_mode=off`は明示overrideで選べるが、
学習時BF16＋compile(default)とは別の数値実行条件になる。
メモリ不足でprecision・batch・解像度を自動変更しない。
native /4 heatmap（180×320）と候補は既存のevidence/gate/保存へ渡し、
格子正規化座標に元動画の `(W−1,H−1)` を掛けてpixelへ戻す。

存在閾値はvalidationでbalanced `(FPR+FNR)/2` を最小化した **0.5380124449729919**。
同点は低FPR、次に高閾値を選び、同じscoreのframe群は分割しない。
observed 85,473、確認済み不在31,885に対してFPR 16.735%、FNR 17.099%。
maskedは除外し、位置誤差条件は含めない。同じvalidationで較正・測定した値で、独立testではない。
実行時の再較正は行わない。model_type・channels・T・解像度・正規化・窓policyの不一致、
空間metadataのない元artifact、strict復元エラーは停止する。
設定と重みの内容はcomponent cache identityに含まれる。

## ボール点と欠損

`ball_detection → ball_points → camera_alignment / ball_triangulation` を使う。既定の `court_side.evidence=ball` でも `ball_points` を使う。
`ball_points.method=current` が既定。検出器のscore閾値と線形gateを通過した観測に、
局所2次運動consensusと短い方向転換の復帰を適用する。`wasb` と `tracklet_dp` は
同じ検出器のgate前heatmapと保存済み候補を使い、入力カメラの実PTSを秒に変換して選択する。
Hydraで `ball_points.max_candidates=1|8` を選択する。各方式の初期値は以下の設定に記載している。[pipeline.yaml](../configs/pipeline.yaml)

| 方法 | 観測選択 |
|---|---|
| `current` | 保存済み検出器出力の採否を開始点とし、従来のconsensusと方向転換復帰を適用 |
| `wasb` | 連続3観測から予測した位置の近くで、最もscoreの高い候補を採用。短い欠測では3点の実PTSから外挿し、時間かframe数の上限を超えると最高scoreから再捕捉する。欠測を挟んで採用したときは連続3観測を集め直す [WASB §3.3 / Eq. 4](https://arxiv.org/pdf/2311.05237) |
| `tracklet_dp` | 4点以上の連続候補を局所2次式で検証し、score・運動残差・欠測・開始終了costを使うDAGで接続。短い欠測は前後のfitが支持すれば接続し、長い欠測後はnull状態から再捕捉する。前後のfitが接触付近で一致し、速度の向きが変わる遷移は `ball_points.tracklet_dp.enable_turns=false` で無効化できる [Zhou et al.](https://doi.org/10.1109/TMM.2014.2380914) |

tracklet生成は各開始frameで、延長候補をscoreと局所残差で順位付けし、各長さで `beam_width` に絞る。
各開始・終了ペアから `max_tracklets_per_span` 件まで保存するため、終了frameごとの上限は
`(max_tracklet_points - 3) × max_tracklets_per_span` 件になる。各軌道片から調べる先行軌道片は、
欠測上限内にある終了frameとその上限で決まる。接続可能な遷移を運動costの小さい順に
`max_transitions_per_tracklet` 件まで保持し、残ったDAG上で経路を求める。探索件数と脱落数は `selection.search` に保存する。

`ball_points` schema v5では、`selection.candidates` の0列目がKの値にかかわらず同一のraw argmaxになる。
復号には検出器のsubpixel設定とsource W−1/H−1変換を使う。K=8の残りは保存済みNMSからnative cellが
重複しない局所peakを採り、`origin` と `local_peak_slot` に由来を保存する。
`nms_top1_available` と `nms_top1_matches_argmax` でNMS先頭の有無とnative cellの一致を確認できる。
候補の `origin` は `missing=0`、`argmax=1`、`local_peak=2`。
`eligible` は同じ検出器score閾値を通った候補を示す。scoreは未較正の検出器値。

`selection` は選択index（0始まり、未割当は−1）、順位（1始まり、未割当は0）、再選択mask、
理由コードと `before_loess_uv_px` を保持する。[理由コードの定義](components/ball/selection/contracts.py)
平滑化後の実観測は `uv_px`、confidenceは選択した候補の元scoreになる。
注釈由来の現行経路では候補表と候補indexが未割当になり、採用した実観測は `smoothing.accepted` で追える。
`smoothing.accepted/rejected` は `source_observed` を分割する。開始点のmaskは `current` では
線形gate後の実観測、候補方式ではscore閾値を通った候補が1個以上あるframeになる。

3方式で同じconfidence重み付きの頑健な2次LOESSを使い、窓幅はsource frame/FPS軸で決める。
候補方式の `selection.track_start` は、初回捕捉と再捕捉で新しい軌道を始める採用フレームを示すbool配列。
LOESSはselectorが記録した境界で区間を分け、再捕捉の前後で座標補正と補間をまたがせない。
selectorが接続した短い欠測や方向転換は同じ軌道に含まれる。`current` の `track_start` は `null`。
局所支持の少ない実観測は元の座標と `smoothed=false` を保持する。
短い区間の補間は `smoothing.coordinates` と `smoothing.interpolated` に保存する。
`observed` は採用した実検出だけで、side・alignment・三角測量へ渡す欠測の `uv_px/confidence` はゼロになる。
有効な観測が2view未満の時刻は3Dでも欠測。 `ball_smoothing.enabled=false` で座標補正を止められ、
`current` では従来どおりconsensusと方向転換復帰も止まる。WASB着想selectorは因果的で、
共通LOESSと検出器の重複窓は未来のframeを使う。

現行pipelineのloadにはv5が必要。galleryは履歴v3/v4も表示できる。実験用のCPU replayでv2検出storeを
読むときは、当時の検出器設定から `BallCandidateDecoder` を作り、`BallPointsInputAssembler` に渡す。
候補方式では `require_timestamps=True` とし、照合した元動画からPTSを読む。

保存済みREADME sceneの比較では、通常runnerのcode fingerprint検証を迂回して旧artifactを
新しい実行identityへ付け替えない。カメラ・人物を固定する実験用replayを別出力として保存し、
元storeの依存鎖・checksum、元動画の明示的なpath対応、再実行したcomponentと固定した配列を記録する。
コマンド・定量比較・表示検証は[CPU replay記録](../../../knowledge/nodes/tennis_scene/000031-run-scene-ball-loess-20261026.md)を参照。


## 成果物

構造化clipのstoreの基点は`<clip>/annotations/tennis_scene/`で、呼び出し側が`store_root`で明示する。
単独動画の入口（`store_root=None`）の基点は`cache.directory/<source digest>`。
DINO＋ViTPose-H はこの基点に保存する。RF-DETR-L または RTMPose-X を選ぶ場合は、
基点の `people-models/<detector>+<pose>/` に `scene.json`、export、公開マーカー、失敗記録を保存する。
単一clip CLI の出力ディレクトリと、一括実行の既定の進捗ディレクトリにも同じ組合せ名を使う。
storeの場所を動画パスの形から推測しない。`cache.directory`はrun IDを含まないARTIFACT pathで、`cache.source=load`で再開できる。

```text
annotations/tennis_scene/
├── scene.json
├── components/<component>/<artifact ID>/<component>.json
├── components/<component>/<artifact ID>/array_0000.npy
├── exports/<scene artifact ID>/scene.npz
├── exports/<scene artifact ID>/scene.metadata.json
└── run.json
```

component JSONは出力schema/version、入力artifact参照、設定・資産・実装識別、source/時間軸、配列参照とchecksum、出自を記録する。
camera scopeはnode名（例`ball_detection/cam0`）と実行identityに含む。
資産identityは有効な機能が読むcheckpointのSHA-256で、ファイルが無ければdefinition構築時に停止する。
大配列は`.npy`へ分離する。読み込みはmmapを使い、メモリにある同じartifactを再利用する。
配列を含む保存・復元結果を下流へ渡すため、同じ実行内と再起動後で型や軸順が変わらない。

出力は一時directoryで完了してから公開し、clip単位のlockを取って`scene.json`を更新する。
中断途中の出力を下流へ渡さず、既存の完成artifactを上書きしない。
`scene.json`の`artifacts`は採用版、`exports.scene`は完成した統合出力とその生成元を指す。
v2では`scene_assembly`、v3・v4では`scene_assembly`に依存する`event_detection`を生成元とする。
[明治4カメラのv5派生版](../README.md#明治4カメラの選手同一性注釈版)はv4のcomponent参照を引き継ぎ、exportを差し替える。
採用componentが差し替わった時点で旧exportへの公開参照を外す。既存のimmutableなexportファイルは保持し、
`scene.json`から統合sceneを読む際にも上流artifactの依存鎖が現採用版と一致するか検証する。
`scene.npz`は派生した統合結果で、component間の受け渡しには使わない。
[`archive.load_scene_result`](../archive.py)に`scene.json`またはstore directoryを指定すると、checksum検証後にその統合結果を読める。
datasetの完成marker（`annotation.json`）は[`orchestration/dataset_publication.py`](orchestration/dataset_publication.py)が公開し、
[generate_dataset](../generate_dataset/README.md)がclipごとの呼出しと結果を管理する。
公開・復元で二つの参照を切り替える共通の入口は `storage.scene_pointers` の
`replace_scene_pointers(root, *, scene, annotation, receipt, recovery)`。
`root` と保存済み `receipt` は `Path`、`scene` と `annotation` は切替先のUTF-8文字列とする。
元のmarkerがない状態に戻す場合は `annotation=None` を渡す。`recovery` は読込エラーに含める復旧操作の文字列。
呼び出し側は `clip_store_lock(root)` 内で切替前後の参照を検証してから呼ぶ。
`.scene-pointer-update.json` は両参照の読み戻しが済むまで復旧記録を指す。
読込中の保留、他の記録による切替、読み戻しの不一致は `ScenePointerUpdateError`（`ValueError` の派生型）を返す。
復旧する書き手は同じロック内で `read_pending_scene_update(root)` の `receipt` を照合し、同じ入口で公開・復元を続ける。
標準pipelineのmarker発行・再利用では、公開するsceneの依存を`body_placement`から
`body_parameters` v2、`hmr2_features` v1、共通の`body_view_selection`までたどり、
採用参照・checksumとclip/人物/segment/frameの対応を検証する。旧身体成果物は明示的に拒否する。

### 動画の選手 ID 連結の公開と復旧

同じ動画・recipe・人物モデルの `run_video_batch` は公開ロックで直列化する。
連結を有効にするときと、公開済みの連結を解除するときは、全クリップで同じ切替を行う。
既存の component store を使い、計画中の採用参照はメモリ上の index に置く。
`load` 指定の成果物は全クリップで記述子と配列の読み込み契約を検証してから計画を実行する。
どれかのクリップで失敗した場合、既存の `scene.json` と `annotation.json` から旧版を読み続けられる。
完成 marker は再構成の識別に加え、連結を有効にしたときの解決済み設定・KPR checkpoint 等の
資産内容を識別する。連結設定を変えても、再構成の component の実行キーは共有する。

全 export とサイドカーを検証してから、公開クリップのロック内で切替前後の参照を保存する。
公開中の index が計画開始後に変わった場合は切替を止める。
動画の `player_identity/.video-scene-update.json` を `prepared` で記録し、変更対象に
`.scene-pointer-update.json` をそろえてから参照を書く。
全クリップの参照を読み戻した後に動画の記録を `committed` にし、各保留を解除する。
保留中の参照は標準の読み込み API が拒否する。
中断後は全クリップを指定して同じ動画を再実行すると、保留の所有者と保存した参照を照合し、
`prepared` なら全クリップを旧版に戻し、`committed` なら新版の採用を完了する。
他の書き手の参照や壊れた復旧記録を検出した場合はエラーを返す。

モデル/設定/上流artifact/入力組立の変更は再計算を必要とする。実行キーの実装識別と公開識別の
`code_sha256` は、`src` 全体のPythonソースのSHA-256を [`provenance/source_identity.py`](provenance/source_identity.py) の互換表で
正規化して求める。互換表は対象ファイルの全ハッシュが一致する変更だけを基準版へ対応づける。
ソース識別が変わると全componentが無効になり、設定・checkpointだけの変更はそのcomponentと依存先を無効にする。
同じソース識別・設定・入力ならcheckoutのcommitをまたいで再利用できる。`event_detection` の
`metadata.ball_events.provenance.code_commit` は計算時のcommitを記録し、cache/loadによる再利用時も保持する。
設定に `code_commit` を含む旧実行キーの `event_detection` には、一度 `execute` が必要になる。
旧公開識別の完成markerを更新するdatasetでは `overwrite=true` を使う。
新しい実装を差す場合は`ComponentNode`へ実装、IO、assembler、bindings、設定を登録する。runner変更は不要。

## execute / load

`execution.<component>=execute`は同一identityの完成artifactを再利用し、無ければ実行する。
`execution.<component>=load`は採用済みartifactを必須とし、モデルを実行しない。schema/version・node名・
入力artifact参照が宣言と一致しなければ停止する。componentが生成したartifactは実行identityも一致を要求する。
`cache.source=load`は全componentの再開検証用。入力や設定が違う通常artifactを暗黙採用しない。

## 単眼 PLCS（＋HTD-Refine）骨格推定の明示選択

既定パイプライン（多視点三角測量＋GVHMR/SMPL-X）は変更せず、`standard_definition(..., overrides=...)` の明示的な差し替えで HMR2・SMPL-X 非依存の単眼 PLCS（＋HTD-Refine Stage B）経路を選択できます。`gvhmr.enabled=false` と組み合わせると HMR2・SMPL-X 資産を要求せずに `scene_assembly` で骨格sceneを生成します。

- **多視点クリップの差し替え**: `monocular_plcs_overrides(camera_ids, config, path_resolver=cfg.resolver)` が `player_triangulation`（`MonocularPLCSReconstructionModule`）と `body_placement`（`SkeletonOnlyPlacementModule`）を差し替え、`standard_definition` が対応する入力アセンブラ（`MonocularPLCSInputAssembler` / `SkeletonOnlyPlacementInputAssembler`）と `skeleton` 単一結合へ自動切替します。
- **単視点クリップの差し替え**: `monocular_plcs_overrides(camera_ids, config, path_resolver=cfg.resolver, single_view_camera_id=cam_id)` はさらに `player_association`（`SingleViewIdentityModule`）と `camera_alignment`（`SingleViewCameraAlignmentModule`）を単視点ローカルコート基準へ差し替え、2視点以上の証拠なしで宣言型 `ComponentRunner` からscene exportまで実行できます（直接呼出し入口 `reconstruct_single_view_monocular_scene` も利用可能）。
- 相対 checkpoint パスは `PathResolver`（`PathRole.CHECKPOINT`）で `ModelSpec.weights` と `factory` の双方から同一ファイルへ解決され、`MonocularPLCSConfig.cache_identity()` は `HTDRefinerConfig` の全パラメータを含みます。

