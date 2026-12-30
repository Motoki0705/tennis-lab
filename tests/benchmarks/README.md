# 実データの診断

再構成済みの試合を読むときは `data/tennis_multiview/matches/<match_id>/` を使う。
診断ごとに必要な保存済み観測や部分boxラベルは各コマンドへ明示する。
[試合内の採用中の再構成](../../src/tennis_scene/README.md#試合内の採用中の再構成)

通常の単体テストには含めない、実データ・固定bundleでの数値診断です。

## Ball Detection

現行の性能・数値診断は [ball_detection/README.md](ball_detection/README.md) を参照。
過去の固定case sweep・障害切分けはknowledgeに記録されたcommitで再現する。

## 人物対応の再較正準備

`association_recalibration_features.py --phase plan --repo <main root> --dataset <clip dataset> --report <new output>` は
[run 12 protocol](../../knowledge/runs/run-i964-recalibration-r12-20260930/protocol.md)に従ってmetadataだけで
無ラベルclipを選び、dev/予約未見との元動画区間の非重複と特徴/重みidentityを固定する。
`association_recalibration_features.sh <main root> <output>` を共有queueの1job
（外側 `timeout -k 10s 7190s`）で呼ぶ。DINO全画面→ViTPose/CLIP、元row保持、
NPZ roundtrip、allocator7GiB、GPU全体9.5GB/RAM/disk監視による停止を含む。fit/採点はしない。
`association_recalibration_audit.py --repo <main root> --plan <plan.json> --preflight <preflight.json> --report <new output>`
は既存dev特徴/track/較正courtの再利用をCPU検査する。小cropの明示的なmask投影と出自を別archiveへ保存する。

run 13の再開は同じ入口の `--phase resume-plan --source-report <失敗run> --report <新規directory>`。
科学的な入力identityを維持し、明示した全長完了cameraのhash・provenance・元rowを再検証する。
未完了cameraは新しいdirectoryで最初から再計算する。旧出力は保持し、黙った再試行はしない。
今回許可された外側timeoutは `timeout -k 10s 16180s`（build込み4.5時間以内）。

`association_recalibration_dev_tracks.py --reuse <run12/reuse.json> --report <新規directory>` は
承認済み9行のmask投影を照合し、該当2cameraをCPU再追跡する。ラベル/採点入口を持たない。

`pipeline_preflight.py --repo <main root> --clip <structured clip> --report <new output>` は
全execute構成のcheckpoint/依存schemaをCPUで検査し、CUDA用の解決済みYAMLを出す。
推論・成果物生成・精度評価の成功とは扱わない。較正後は `--association-config <project-relative YAML>` を渡す。
次runのfull-pipelineの実行条件は[qualification plan](../../knowledge/runs/run-i964-recalibration-r12-20260930/qualification-plan.md)を正本とする。

## 人物追跡の数値互換

`person_strongsort_parity.py --upstream <別途取得した固定版> --weight <AFLink重み> --report <JSON>`は
ラベルを使わず合成trackletでAFLinkの前処理・学習済み推論の数値互換を確認する。
`person_kpr_parity.py --upstream <公式repoの固定checkout> --repo <main root> --features <run-7 root> --report <JSON>`
は同じ実dev cropで上流とportのstate key・prompt・native outputをCPU照合する。
#964の追跡方式・選別・検出sourceの比較入口（run 1〜11）は廃止した。knowledgeに記録されたcommitで再現する。

## Meiji ball holdout

`ball_detection/detection_holdout.py` はMeiji datasetの3cam test全体で、ft-e13と
混合FTのvalidation選択checkpointを同じ条件で比較する。checkpointの選択は学習側で済ませる。
既定のtestはvideo_001、63 camera-clip / 36,006 frameで、数が違う入力は停止する。
モデル・入力サイズ・保存された正規化の一致、train/valへのvideo漏れ、全frameの一意性を検証する。

- 保存済みJPEGをcheckpoint入力サイズへINTER_LINEARでresizeし、公開predictorが一度だけ正規化する。
  stride 4 / tail backfill / max-score集約（同点は後窓）、subpixel有効。
  短いclipの末尾反復も出力は元frameだけ。候補もargmaxと同じ窓から採る。
  座標はnormalized×(stored W−1,H−1)÷保存時の幅の比で元動画画素へ戻す。
- 主指標はobserved注釈に対するscore >= 0.5 / 20 source pxのrecall。
  欠損数、大誤検出数、受理した全予測のp95、低scoreも含むargmax p95を併記する。
  未解決/未レビューは負例にしない。point_kind別の推定位置とvisibility行は参考値で、
  visibility行は位置のある推定ラベルも含む。top-K recallは閾値なしの候補上限を示す。
- `--poses` は#933の保存済みstore root。media hash・camera・frame数・fps・解像度と
  descriptor/配列のchecksumを検証してCOCO17手首だけ読む。conf >= 0.5の手首と
  注釈球の最短距離 <= 100 source pxをnear_wrist、超過をflightのproxyとする。
  pose/有効手首/球位置の欠落はunknown。poseが存在する部分集合への選択バイアスと
  coverageは`protocol.json`に残す。閾値はCLIで明示変更できる。
- trajectory gateは使わない。保存済みの720p JPEG経由でもあるため、#932のraw動画＋gateと
  絶対値を直接同一視しない。poseは層別だけに使い、検出器の入力はRGBのまま。

```bash
PYTHONPATH=. .venv/bin/python tests/benchmarks/ball_detection/detection_holdout.py \
    --meiji <元repo>/data/ball_detection/meiji \
    --poses <元repo>/outputs/player_association/evaluate/meiji_clips/i933-observe-v1-20260927/stores \
    --baseline <ft-e13 checkpoint> --treatment <validation選択checkpoint> \
    --report <新規出力先> --phase preflight --device cpu
```

同じ入力引数で`--phase infer --device cuda`を共有training queueから実行する
（preflightと推論は別の新規出力先を指定）。raw argmax・score・候補・窓の出自と
参照座標/手首距離を圧縮NPZへ保存し、`metrics.json` / `metrics.csv` / `comparison.md`を作る。
全frameの完了前には最終比較を出さない。GPUや元データがなくても
`--phase summarize --report <推論出力先>`だけでchecksum/順序を検証して再集計できる。
条件変更の再集計は出力directoryを複製して`protocol.json`の`metrics`を明示変更する。
元のrunは保持し、変更した条件は別の比較として記録する。

## Pipeline診断

- `court_side_clip000_diagnosis.py --qualification <failed run> --output <new directory>` は
  clip_000のball gateとcourt_side停止をCPU再現し、観測view別の元cost平均を分解する。
  production phaseはlabelを開かず、規則・閾値・storeを書き換えない。

- `pipeline_stop_collection.py --report <qualification root> --queue <shared queue> --job <id> --output <new directory>`
  はclip_000のcourt_side停止をCPUで回収する。保存済み全artifactのhash/型/依存と人物元row・box・pose、
  GSI非観測を読み取り専用で照合する。runner再開・label参照・scene完走検証は行わない。

- `pipeline_preflight.py`でroot/重み/source/全execute recipeをCPU検査し、名前付きassociationは
  `--association-config <project-relative YAML>`で指定する。
  `pipeline_qualification.sh <main root> <report>`はhash付きplan/preflightを持つ新規出力へ
  全componentを実行し、別のCPUプロセスで全artifactの依存/hash/型・sceneの全配列・GSI非観測を検証する。
  全長3cameraと最終sceneのコート平面を1動画に描き、全frameを読み戻す。人手label/importは使わない。
  resource=allの共有queueと外側timeoutを必須とし、buildから動画までresource guardで監視する。

- `ball_detection/detection_evidence.py`: [ball検出証拠](../../src/tennis_scene/pipeline/README.md#ball検出証拠)の
  実clip検証。既定pipelineのball nodeだけを全cameraで実行し、native heatmap・候補・patchを
  `--report/store` に保存する。checksum/型/shapeを検証してdiskからload-onlyで再開し、
  `qualification.json` に各cameraのartifact参照・shape・候補数・gateで非観測になったframeの
  生候補数を記録する。精度比較ではない。GPU実行は共有training queue経由:

  ```bash
  PYTHONPATH=. .venv/bin/python tests/benchmarks/ball_detection/detection_evidence.py \
      --repo <元repo> --clip <構造化clip> --report <検証出力先>
  ```

- `coco17_placement.py`: 身体配置の数値診断。入力と使い方は[motion_alignment](../../src/tennis_scene/motion_alignment/README.md#保存済みデータでの確認)を参照。
- `player_association_clips.py`: camera間の人物対応を、ラベル付きclipで評価するための観測。`observe`（GPU、共有training queue経由）は
  court検出・校正と、人物検出・tracking・poseをcameraごとに`--report/stores/<clip>`へ実行する（ball・身体・再構成は無効）。
  trackingが停止したcameraは停止理由と証跡を、完走したcameraは全trackの観測frame数を`observe.json`に残す。
  `--phase sheets`（CPU）は保存済みtrackから、camera別に全trackの等間隔crop（frame番号付き）を`--report/sheets/<clip>/<camera>.jpg`へ描く（ラベル作成の確認用）。
  `--phase labels`（CPU）はreview YAMLの人物割り当てを、trackerに依存しないboxラベルへ変換する（`--review`、保存先はdataset内）。
  ラベルの形式と作成手順は [player_association](../../src/tasks/player_association/README.md#評価ラベル) を参照。

  ```bash
  R=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
  DATASET="$R/data/tennis_multiview/matches/match_001"
  OUT="$R/outputs/player_association/evaluate/observations/example-run"
  bash tests/benchmarks/build_dino_extension.sh "$R" "$OUT/dino_extension" && \
  PYTHONPATH=".:$OUT/dino_extension/lib" TENNIS_LAB_DINO_EXTENSION="$OUT/dino_extension/lib/MultiScaleDeformableAttention.so" \
  .venv/bin/python tests/benchmarks/player_association_clips.py --repo "$R" \
      --dataset "$DATASET" --report "$OUT" --clip match_001/clip_000
  ```

  `--phase calibrate`（CPU）は、ラベルの無い観測済みclipの擬似ラベル（camera間のtrackの組を足元距離で分ける）から、
  幾何の`sigma_m`と外観の`slope`・`center`を当てはめて`calibration.json`へ書く（ラベル付きclipを指定すると停止する）。
  `--phase evaluate`（CPU）は、ラベル付きclipを`--config`（既定は[player_association README](../../src/tasks/player_association/README.md)の候補A、
  `--geometry-only`で外観なし）で対応付けて採点し、`evaluate.json`とclipごとのコート平面の図（`figures/<clip>.png`）を書く。
  どちらも`--sides`で渡した注釈ballに基づく保存済みコート向き判定を読み、trackの外観を`--report/appearance`にcacheする。
  `SIDES`には観測した試合clip ID（例では`match_001/clip_000`）の判定を含むJSONを指定する。

  ```bash
  SIDES="$R/outputs/court_side/evaluate/observations/example-run/decisions_v2.json"
  PYTHONPATH=. .venv/bin/python tests/benchmarks/player_association_clips.py --repo "$R" --phase evaluate \
      --dataset "$DATASET" --observe "$OUT" --sides "$SIDES" \
      --device cpu --players-per-side 2 --clip match_001/clip_000 \
      --report "$R/outputs/player_association/evaluate/association/example-run"
  ```

- `player_association_reserve.py --repo <元repo> --dataset <ラベル付きdataset> --report <新規出力先>`（CPU）は、人物処理の設計・評価・
  擬似ラベル校正の履歴とclip metadataだけを読み、各動画から600frame以上の最長の未使用clipを予約する。
  datasetの`annotations/player_association/unseen_protocol.json`を更新し、旧予約・選定/除外理由・hashをreportへ保存する。
  映像をdecodeせず、ラベルを作らない。未ラベル・調整未完了・評価試行0の予約だけを変更できる。

## 凍結後の人物未見評価

`person_unseen_freeze.py --repo <main root> --dataset <clip dataset> --report <唯一の出力先> --target <git内freeze.json>` は
予約映像を開かず人物設定・全資産hashを固定する。公開する `freeze.json` は論理名とハッシュを保持する。
ローカルパスは生成時にGit共通ディレクトリの `person-unseen-freezes/` に保存される。
run 16/17の推論・一回採点・比較動画の入口は廃止した。knowledgeに記録されたcommitで再現する。
対象・指標・限界・凍結の根拠は[run16](../../knowledge/nodes/player_association/000006-run-i964-unseen-r16-20261001.md)を参照。

`person_unseen_labels.py --phase views --report <未見出力> --output <新規dir>`はraw artifactと元映像だけからblindラベル用cropを作る。`details`は`--requests <JSON>`のtrack/frame範囲を拡大し、`labels`はoutput内のclip別review.yamlを既存schemaへ変換する。

## 旧2D Refiner実験

GMM・2D Refinerとそれに依存するcontext / confidence / court-side比較の実行入口は廃止した。
過去の結果・制約・再現commitは `knowledge/nodes/ball_refiner/` と `knowledge/nodes/court_side/` に保存している。
現在の3D Refinerの学習・比較は [task README](../../src/tasks/ball_refiner_3d/README.md)を参照。

## 途中の保存の写し

`mono_scene_fm_checkpoint.py --commit <commit> --condition e036-b --work <2.6 GB 書ける場所> --output <JSON>` は、
[自己修正 FM](../../src/tasks/mono_scene_fm/selfcorrect/README.md#ジョブ) の途中の保存が、書く前に進んだ更新の値を含まないかを、
その commit のコードと本物の大きさの網で確かめる。入力は乱数で、GPU の使用は 10 GB まで。
続けて、写しをやめたコードでも別のプロセスで動かし、違いを見つけられることを確かめる。どちらかが外れれば終了コードは 1 で、
先に終わった方の結果は JSON に残る。
`--small` は CPU の小さい網で、入口の確認だけに使う。

## エンコーダーの回転位置の表

`python -m tests.benchmarks.mono_scene_fm_rotation --allmatch <videos/ のある所> --cache <エンコーダーのある所> --output <JSON>` は、
[回転位置の表を使い回す注意](../../src/tasks/mono_scene_fm/redraw/README.md#呼び方)が、公式の注意とビット単位で同じ特徴を出すかを GPU で確かめ、
時間も比べる。手元にある学習の視点とその反転を、学習と同じ `Redraw.encode` に通す。32 時刻と 1 時刻の窓では、全部の層の出力も比べる。
1 ビットでも違えば終了コードは 1。GPU は 9 GB ほど使う。
