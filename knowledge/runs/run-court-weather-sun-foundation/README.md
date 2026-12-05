# B00の天候・太陽光比較で使う固定入力

対象は [#2710](https://github.com/Motoki0705/tennis-lab/issues/2710)。

## 検証設計

通常の `train_data_scaling` 入口で、順序付きsubsetの教師と画像サイズを保持したまま、指定した学習IDだけのJPEGが変わることを検証する。既存の `test_subset_preserves_order_and_supervision` と同じCPU描画fixtureを使い、対象外の学習・validationのRGBと全学習画像のKP14・SEG・LINE・semantic LINE・poseを照合する。異なるsubsetへの適用、学習外ID、重複ID、画像ハッシュ・画像サイズの不一致は読み込み時に検出する。既存の6更新CPUテストは、checkpointの実画像評価が入力の差し替えを検出する契約も確認する。

B00の実データでは、元のscale publication、全選択ID、軌道の排他、全選択JPEGのハッシュ、変換条件の件数を照合する。A0 JPEGを指定編集IDへ渡した試験では、全2,048件のJPEGと教師がA0に一致することを確認する。大量描画を伴わないCPU検証と、設定を固定したGPU速度確認を使う。

本番投入のCPUテストは有効な公開物に加え、欠損・改変・不合格・別視点のQA、variantの改変、同じ件数での編集ID誤り、JPEGの改変を検出する。fitのjob IDをvalへ渡し、fit失敗時はCUDAを初期化せず終了することも確かめる。

## 共通の視点とデータ公開

元プールの `scene-1.train.subset.json` の順序を保ち、B00の2面のうち `court-000` を教師対象とする最初の2,048件を使用する。元プールで保留した3軌道はseed 42の安定ハッシュ順に、校正・生成QA 32枚、合成stress 32枚、fit時の共通合成val 16枚に1軌道ずつ割り当てる。各軌道では元のval subset順の接頭部を使う。これにより合成stressは下流のfit入力からも分かれる。 [元プールの記録](../../nodes/synthetic_data_generation/000028-run-court-scene-diversity-6000-v1.md)

学習IDの半数を軌道ごとにseed 42で選ぶ。奇数件の軌道では切り上げる軌道の半数をハッシュ順で決めるため、各軌道の編集率は元の半数から最大0.5件だけずれる。雨／霧と弱／中は各256件。天候状態はclip内の時刻と粒子seedで識別し、学習では各状態を8視点で共有する。校正とstressのclip・seedは独立させる。太陽の36設定は各28件以上で、余り16件を方位ごとに4件、高度・強度ごとに5・5・6件ずつ配る。方位はコート座標の+Xから+Y向き、高度は水平面から+Z向きを正とする。

次の入力を指定して `prepare.py` を実行する。元プールとTCD storeは作業先と同じファイルシステム上の読み取り専用入力として扱う。作業先はworktreeの `outputs/court_detection/campaign/weather-sun-ablation-v1/inputs` を使用した。B00のcacheをhard linkし、元のrenderer・品質・geometry指定でB00だけのdataset-versionを公開する。キャッシュ不足はエラーになる。準備はCPUのみ。

```bash
export PYTHONPATH=.
tl parent-local-jobs start --name court-weather-sun-inputs --cpu-slots 1 --memory-mib 2200 -- \
  env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B -u knowledge/runs/run-court-weather-sun-foundation/prepare.py \
  --source-pool "$SOURCE_POOL" --scene-root "$B00_SCENE" --raw-video "$B00_RAW" \
  --real-store "$TCD_ROOT" \
  --registry knowledge/runs/run-i2633-court-viewpoint-comparison/registry.json \
  --output "$CAMPAIGN/inputs"
```

- `SOURCE_POOL` は `court_scene_diversity_6000_v1/3bd19ead3bd384467afe6aeb3b453d5d5677368f19f4480d7dab1e712ad90487.dataset.json`。 `B00_SCENE` は `synthetic_data_generation/scenes/B00`、 `B00_RAW` は同じストレージの `synthetic_data_generation/raw/B00.mp4`。
- `view-manifest.json` の `samples` が視点・順序の正本。 `camera` はフル959×539のKとメートル単位のカメラ姿勢、 `camera_to_nht_scene` はNHT向けの剛体姿勢を持つ。 `target_projection` はv3のKP14と可視性、 `target_court` とカメラでpose教師を再構成できる。別のレンダラーでも同じK・サイズ・座標変換を使う。
- `foundation.json` は凍結ハッシュ、A0公開・ID照合の結果、分布、実画像照合の記録。 `pool/A0.train.subset.json` と `pool/common.val.subset.json` を `train_data_scaling` の `data/source=synthetic_court_dataset_subset` で指定する。 `paths.data_root` と `paths.artifact_root` はともに `$CAMPAIGN/inputs`。実画像のrootは `tcd`、registryはartifact rootに対する `registry.json`、 `paths.output_root` は `$CAMPAIGN`。
- 校正で確定する粒子数、強度対応、共通HDR、日輪幅、天空光、色温度、露出、白色点、tone mapping、および各生成器のcommit・依存・重みは `pending`／`null`。これらとW/Sの画像ハッシュは、凍結したview manifestを参照する各条件の公開receiptに保存する。

W/Sの生成器は `samples.train` の `edit` がある各IDについて、 `<base_sample_id>.jpg` を959×539のRGBとして出力する。入力JPEGの版、生成設定、依存・重みハッシュは条件ごとのJSONに `generator_commit`、 `dependencies`、 `weights`、 `settings` と `failed_sample_ids` で渡す。 `publish.py` は編集対象1,024件との一致、全A0 JPEG、全疎教師のハッシュを検証し、生成時の失敗、同一JPEG、欠損、余分な画像を拒否する。下流学習に使う公開では、同じ方式の32視点no-edit出力から共通 `qa_metrics.py` が作った合格レポートを `NO_EDIT_QA` に渡す。`publication.json` に学習順の全画像のハッシュと `no-edit-qa.json` のSHA-256を保存する。

```bash
export PYTHONPATH=.
.venv/bin/python knowledge/runs/run-court-weather-sun-foundation/publish.py \
  --inputs "$CAMPAIGN/inputs" --view-manifest-sha256 "$VIEW_SHA" \
  --condition "$CONDITION" --edited-jpegs "$EDITED_JPEGS" --provenance "$PROVENANCE" \
  --no-edit-qa "$NO_EDIT_QA"
```

W/Sの学習はA0と同じtrain/val subsetに加え、 `data.source.appearance_manifest=pool/appearance/$CONDITION/variant.json` を指定する。残り1,024件のバイト列は同じA0 storeから読み、教師と順序も元のsubsetに従う。各方式で32視点のno-editの交点変位と露出、および雨・霧や影の強度を確認する。 [下流の入力契約](../../../src/tasks/court_detection/scaling/README.md#appearance-variants-of-ordered-subsets)

### 公開した入力の照合

B00の採択キャッシュ6,935枚を再利用して新規描画0枚で公開した。学習2,048枚は18軌道で、QA・stress・fit用合成valは相互に独立した各1軌道。学習の編集集合と全体の比率差は、焦点距離の区分で最大0.10ポイント、renderer-visible KP数の区分で最大1.17ポイントだった。学習の天候128状態について各8視点の時刻とseedの一致も確認した。A0のJPEGで差し替えた試験では、学習2,048件すべてでRGBと疎教師がA0と一致した。

次のファイルは `outputs/court_detection/campaign/weather-sun-ablation-v1/inputs` からの相対パス。

| ファイル | SHA-256 |
|---|---|
| `view-manifest.json` | `a253af5aff4927cc5dabdca095149e8bf7662e4d3136222637333ac89504494b` |
| `pool/A0.train.subset.json` | `1a87b296bb5cd812bd3d9fb3269ae44ccebb3467ebdb499d551c6173a1f95382` |
| `pool/common.val.subset.json` | `ace54e2a11e7efaee7f2351cedffa393994166930cbfba9bdfdfb686beabb28e` |
| `pool/stress.val.subset.json` | `fa0642aeef80ed5156c157137d1efc6e0c353791c425eb38f81818c25ceecef6` |
| `foundation.json` | `3cdf7b274b9fbbe68f391c8e41ea994504d617b419b0beb5dc51dbc374881b8d` |
| `registry.json` | `b642a2dd84e4b9d0d68cdd61747dade1ef449cf86174daa163f6fc28ec7ede93` |

## 実画像の層別案

`real-video-v1`、seed 42は既存の固定版を使う。valは4,468枚・249動画、testは4,372枚・249動画。B00の `raw/B00.mp4` は元の `raw/tennis_court.mp4` を示すsceneの `source/video.mp4` とSHA-256で照合する。2026-05-24の撮影時刻と、2024-03-15に公開済みのトーナメント動画からなる元TCDの収録元を照合し、画像類似度は定量の補助証拠に使う。 [TCDの収録元](https://github.com/yastrebksv/TennisCourtDetector/blob/e5cd4f1ce26b15361700d3d89e068cbf0e82749e/README.md#dataset-collection)

TCDのdescriptor・index・全8 shardを検証し、動画のval/test重複は0だった。B00撮影491フレームとTCD全8,840枚の画像ハッシュの最小Hamming距離は14/63 bitで、閾値6以下の組は0。収録日の前後関係と併せて、B00元動画の混入を示す組は見つからなかった。会場名単位の照合は未実施。

モデル予測を見ずに両splitの全件を動画・フレーム順のコンタクトシートから判定する。暗部や細い雨筋は原寸で確認する。異なる悪条件が同時に見える場合は複数タグを付ける。通常は悪条件が見えず判断に十分な画質がある画像、unknownは判定材料が不足した画像とする。

| タグ | 画像上の判断材料 |
|---|---|
| 強い影 | 濃い投影影の境界がコート面・白線を横切る、またはコートの広い範囲で明暗が明瞭に分かれる |
| 逆光 | 画面の光源、フレア、白飛びした方向などの手がかりがあり、その反対側に暗いコートや人物が見える |
| 雨 | 雨筋、着水や飛沫などが見え、動画内の前後フレームとも整合する |
| 霧 | 手前に比べ遠方のコントラストや輪郭が奥行きに沿って低下し、前後フレームでも続く |

固定CSVに `sample_id, video_id, split, tags, evidence` を記録し、registryと同じ順序で全IDとの1対1対応を確認する。判定は4〜8秒／枚を仮置きすると約10〜20人時。unknownと各タグの独立動画数、複数タグの重複数を見直してからCSVハッシュを固定する。testタグは層別集計に使う。雨・霧の件数が足りない場合は、その条件の頑健性は未検証と記録する。

## 速度確認

`speed.py` はA0で100更新、warmup 10更新、同じ凍結ViT-B/16・幅768の8層Transformer・DPT512・BF16・長辺512・batch 8を使う。compileを無効にし、最終更新checkpointを1件保存する。fitの最終validationは共通合成16枚と実valの先頭256枚で計時する。20分枠の速度確認なので、全val/testの所要時間は同じbatchサイズの定常時間から推定する。

```bash
export PYTHONPATH=.
timeout --foreground --signal=TERM --kill-after=20s 19m \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B -u knowledge/runs/run-court-weather-sun-foundation/speed.py \
  --campaign "$CAMPAIGN" --checkpoint-root "$CHECKPOINT_ROOT" \
  --external-asset-root "$EXTERNAL_ASSET_ROOT"
```

このコマンドは共有training queueに登録する。 `runs/speed-a0-s42/speed.json` に初期weightとdraw順のハッシュ、更新ブロック、CUDA allocated/reservedのピーク、checkpoint書込／読込時間、validation見積もりを保存する。全条件のUはこの速度を使って親が決める。 [queueの登録手順](../../../.agents/skills/training-queue/SKILL.md)

100更新の実測値と予算計算は速度確認ノードに記録した。 [A0速度確認](../../nodes/court_detection/000085-run-court-weather-sun-a0-speed-20261202.md)

### 本番の学習と実val

A0の入力と設定は他条件の生成結果から独立して凍結済みのため、共有GPUの空き時間を抑える目的で、親の判断によりA0のfitと実valを先に投入する。本番5条件の設定は1,200更新、warmup 120、seed 42、compile無効。fitでは最終更新に共通合成val 16枚と実val 4,468枚を1回検証し、checkpointを1件保存する。元の生成6 GPU時間、下流6 GPU時間の上限は2026-12-04の合意で撤廃された。消費GPU時間は各段階で記録する。 [合意記録](https://github.com/Motoki0705/tennis-lab/issues/3179#issuecomment-7411562936)

W1/W2/S1/S2は方式ごとの公開後に、fitと依存する実valを次の1コマンドで共有queueへ登録する。CPUで `variant.json` のSHA-256、学習順の編集ID 1,024件、JPEGのサイズとハッシュ、凍結した32視点のno-edit QAを検証する。QAは長辺512で交点の追加変位p95が2 px以下、欠損4点以下、全32枚の有限画像が条件。登録時のvariantとQAのSHA-256を両jobに渡して実行入口で再照合する。fitは成功したA0の初期weightとdraw順を各更新の前に照合する。valは同じ条件のfitが成功し、最終checkpointのSHA-256が一致した場合に実行する。

```bash
export TRAINING_QUEUE_DIR=/home/kamimura/projects/tennis-lab/.training_queue
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B knowledge/runs/run-court-weather-sun-foundation/enqueue.py \
  --campaign "$CAMPAIGN" --condition "$CONDITION" --session "$SESSION" \
  --checkpoint-root "$CHECKPOINT_ROOT" --external-asset-root "$EXTERNAL_ASSET_ROOT"
```

`production.py` は標準の `train_data_scaling` を使い、学習開始時に初期weightのSHA-256を `fit-start.json` に書く。最終checkpointは5条件共通で、同一ファイルシステム上の一時ファイルへモデル・optimizer・step・乱数状態を含む全payloadを直接書き、flushとfsync後に原子的に置き換える。保存直後に初期weight、実際の9,600 draw、checkpointの各SHA-256を `fit-checkpoint.json` に記録する。最終validation完了後に両方の記録を照合できる `fit-receipt.json` を書く。

学習用workerは4。5条件ともfit中のvalidationは0 worker。validationは評価用の画像変換と同じDataLoaderのbatch・padding・順序・集計を使う。独立した実valは標準の評価入口を使う。

queueは `resource=all`、各本番jobは59分の実行枠。10 GiBのsystemdメモリ上限を設け、ホストRSS、scopeの匿名ページ・マップ済みページ、GPU全体のピークを `telemetry/` に記録する。scopeの匿名ページとマップ済みページの合計が最大になった時点の各プロセスのRSSも残す。GPU全体の使用量は開始時に `nvidia-smi`、実行中にNVMLのメモリカウンターを5秒間隔で確認する。PyTorchの割当と予約のピークはfitとvalのreceiptに記録する。

2026-12-05のA0初回は、両jobともqueueサービスの `PATH` に `nvidia-smi` がなく、資源計測の起動時点で終了値1になった。fitのqueue占有は0.74秒、valは0.47秒で、学習・評価プロセスの起動前だった。初回の計測receiptは `telemetry/A0-s42-fit.json` と `telemetry/A0-s42-val.json` に保存した。修正後はWSLのドライバーディレクトリも明示的に探索する。

同日の再投入は1,200更新とcheckpoint保存まで進んだ。続くvalidation中にjob全体の匿名メモリとマップ済みページが8.16 GiBに達し、運用上限の8 GiBで停止した。GPU全体のサンプルピークは11.65 GiB。fitのqueue占有は31分09秒で、依存する実valはfitの失敗を検出して採点前に終了した。保存済み `update-00001200.ckpt` はCPUで読み込めた。初期weightとdraw順の実行時ハッシュ、およびvalの結果は欠測。 [再投入の記録](../../nodes/court_detection/000086-run-court-weather-sun-a0-fit-20261205.md)

3回目の短縮計測では、対照がvalidation開始前のcheckpoint保存中に8.025 GiBに達して停止した。0 worker側は10 batchを完走したが、対照とのvalidation照合が成立せず、依存する本番fitと実valは処理開始前に終了した。CPUの小規模計測では、同じ値を保持する一時ファイルへの直接保存で、保存時に増えるRSSを132.24 MiBから3.24 MiBに抑えられた。 [比較計測と原因の記録](../../nodes/court_detection/000087-run-court-weather-sun-a0-validation-memory-20261205.md)

4回目の短縮比較では、同じ10更新checkpointを両方で直接保存した。0 worker側は10 batchを処理し、4 worker側はvalidationの最初のbatch前にホスト8 GiBの上限で停止した。本番fit・実valは依存確認で終了した。 [直接保存での再計測と終了状態](../../nodes/court_detection/000087-run-court-weather-sun-a0-validation-memory-20261205.md#直接保存での再計測)

5回目は4 worker側の短縮比較だけホスト10 GiBで再計測し、固定重み・10 batchの入力ハッシュ・全50指標が、SHA-256で固定した0 worker側の計測票と完全に一致した。本番fit-r5はこの照合を通過して起動し、マシン再起動に伴う終了値143で中断した。実val-r5はGPU割当前に取り消した。 [照合と中断の記録](../../nodes/court_detection/000087-run-court-weather-sun-a0-validation-memory-20261205.md#入力と指標の一致および本番fitの再投入)

6回目は `CONDITION=A0` で `--after-probes "$CONTROL_JOB" "$SERIAL_JOB"` を指定し、一致を確認済みの2件で本番fitと実valを登録した。中断したfitにはcheckpointがなかったため、設定と空の計測ファイルを別名で保管して更新0から実行した。本番の出力先はA0が `runs/A0-s42-r6`、W/Sが `runs/$CONDITION-s42`。種別ごとの実valは `evaluation/$RUN_NAME/val/val-receipt.json` に保存する。A0の実valの入口で、旧 `runs/A0-s42` と今回のcheckpointのファイル・モデル状態のSHA-256を比較して記録した。

fit-r6と実val-r6は完了した。最終checkpoint、初期重み、9,600 draw、凍結した実val 4,468枚の順序を照合した。W1/W2/S1/S2は公開時のQAを満たした条件から、このA0のfit記録を参照して投入できる。 [A0の実val指標・実行時間・資源・ハッシュ](../../nodes/court_detection/000088-run-court-weather-sun-a0-production-20261205.md)

実testは5条件がそろった時点で同じ条件で評価する。 `FIT_CHECKPOINT` は該当条件の `update-00001200.ckpt`。以下のscaling評価に加え、原画像座標のKP誤差とH成立率に使う後処理を条件間で共通にする。

```bash
.venv/bin/python -m src.tasks.court_detection.scripts.evaluate_ablation \
  --checkpoint "$FIT_CHECKPOINT" --expected-step 1200 --split test \
  --series weather-sun-ablation-v1 --data-root "$CAMPAIGN/inputs" \
  --artifact-root "$CAMPAIGN/inputs" \
  --output "$CAMPAIGN/evaluation/$RUN_NAME/test"
```
