# Meiji-4camのボール観測選択比較

[#2833](https://github.com/Motoki0705/tennis-lab/issues/2833) の固定入力による比較。

## 評価前の検証計画

- 4foldの除外cameraと固定分母は `test_fourfold_callback_and_geometry_are_invariant_to_heldout_evidence_and_labels` と `test_paired_bootstrap_resamples_whole_clips_with_their_support` を再利用する。run側では同じcameraの選択が全視点と全retained foldで一致し、Cの採否・座標・confidence・平滑化前座標が保存済みv4と一致することを全clipで照合する。
- 2D幅は小さな手計算入力で検証する。4・10・20 pxの厳密な境界、欠測・確認済み不在の分母とTPの変化、LOCO・gross error不変、同じ予測から得た候補上限を確認する。評価基盤の画像境界は `test_2d_scoring_uses_native_image_bounds_before_and_after_loess` を再利用する。
- 事前固定の検証は、Kペア共通設定、G8-contの一差分、val完了への束縛、選択commitと再起動ガードを確認する。短時間のCPUテストと、valの1 clip（各方式、全4view＋4fold）による入出力の試走を使う。固定testは選択commitの後に一度だけ開く。

## 固定入力と採点

検出器はConvNeXt T8の既定 `i935-mixed-ft-s42-epoch09.ckpt`、score ≥ 0.5。候補枠の先頭はnative heatmapから復号したargmax。K=8は同じargmaxに保存済みの局所peakを最大7個加える。Kごとに同じ閾値を適用する。4台の元映像のSHA-256とフレーム軸を照合し、提示時刻をselectorへ渡す。現行Cは保存されたlinear gate後の観測から再生し、v4の出力と照合する。W/Gは閾値を通った候補を選び、同じ座標LOESSを適用する。再捕捉点でLOESSの区間を分ける。三角測量の入力は採用した実観測に限る。 [共通検出入力と参照来歴](../run-i2741-meiji-ball-evidence/README.md) · [実験計画とSHA-256](plan.json)

幾何は #2831 の全69clipのコート・人物由来inventoryに固定。Meiji-4cam multiview-v5の47/11/11分割のうちvalとtestを評価する。1台の選択をそのcameraの証拠と提示時刻だけで計算し、全視点およびそのcameraを含むfoldで同じ配列を使う。全視点と4foldは同じ三角測量設定で別々に再構成する。foldごとに入力cameraのSHA-256を記録し、除外cameraへの投影は採点段で計算する。 [評価基盤](../../../src/tennis_scene/evaluation/ball3d/README.md)

2Dの主評価はFHD相当10 px未満。元画素換算は `10 × hypot(W,H) / hypot(1920,1080)`。全映像1920×1080なので10 pxに一致する。4 px未満は既定の元画素幅、20 px未満はFHD相当。3幅を同じ選択・座標に適用する。外部2D参照の `observed` を主にし、`candidate_supported`・`estimated`・`interpolated`・`approved_all` とAI目視を個別に集計する。grossは出力のある参照点で10・20・40 FHD相当pxを超える場合。4fold LOCOは参照のある固定分母で欠測・無効投影・20 FHD相当px超をfailureとし、誤差分位数の母数は投影有効点。真の接触近傍は独立したイベント列のshot・bounce・netの±3 source frame。clip bootstrapは両条件を対にして2,000回、seed 42。同一収録内11clipの差を推定する。 [採点スクリプト](measure.py) · [外部参照とAI目視の由来](../run-i2741-meiji-ball-evidence/README.md)

下流は `event_detection.method=rule` の既定 `RuleThresholds` と同じ関数を全視点・各foldへ適用し、shot・bounce・net接触を±2 source frameで1対1照合する。#2363の球依存を含まない3D関節列から左右hipの中点と両wristを作り、全条件・foldで共有する。#2363の人物再構成失敗clipは同じruleの球単独経路を使う。人物入力のdescriptor、来歴、共通幾何への座標一致を照合する。全イベント注釈を使う評価に加え、外部参照の各statusまたはAI目視で既知のcamera-frameが1台以上あるフレームに評価coverageを絞った値を出す。後者ではcoverageから外れた事象・予測も落ちるため、少数の監査フレームでの感度として扱う。 [#2363の人物再構成](../run-i2363-trt-player-video/README.md) · [event呼び出し](predict.py)

## valの設定選択規則

W系は既定の約60 FHD pxのゲートを中心に約40・60・80 pxを比較する。G系はfitとlinkの許容幅を同方向に動かした3設定を比較する。各設定でK=1・8を実行し、外部2D参照 `observed` のshot・bounce・netの各窓について、2D F1・2D欠測率・LOCO failure・coverageのC比を使う。1ポイントを超える最大劣化が最小になる設定を優先し、同値ならKペアの全体quality平均で選ぶ。qualityは10 px F1、LOCO coverage、`1 − LOCO failure` の平均。G8-contは確定したG8の `enable_turns` だけをfalseにする。方式の推奨には3つの全体指標でC以上、いずれかで1ポイント以上改善、かつイベント窓の最大劣化1ポイント以内を求める。該当がなければCを選ぶ。設定・幅・規則の正本は固定計画。 [固定計画](plan.json)

## 再現手順

固定検出store・#2831の幾何inventory・#2363のアーカイブを読み取り専用で使う。`--output` は `outputs/` 配下の新しい作業ディレクトリ。予測・視認用動画はそこで保存し、Gitには集計とdigestを残す。準備と各評価は親CLIの独立ローカルjobとして実行する。 `repro.sh` はCPUの数値計算スレッドを1にし、1分割分のchecksummed mmapを保持できるようopen fileのsoft limitを確保する。 [実行入口](repro.sh)

```bash
run=knowledge/runs/run-meiji-ball-selector-comparison
shared=/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs
out="$PWD/outputs/meiji-ball-selector-comparison"
inputs=(
  --evidence-root "$shared/parent-2741-issue-2741-data/tennis_scene/precompute/meiji-ball-evidence/i2741-v1"
  --geometry-root "$shared/parent-2741-issue-2741-eval/loco-geometry/inventory-main"
  --archived-clips "$shared/parent-2278-issue-2363-primary/i2363/i2363-all-v1/inputs/dataset/videos/video_000/clips"
)

PYTHONPATH=.agents/ops .venv/bin/python -m parent.local_jobs start --name meiji-val-inputs -- \
  bash "$run/repro.sh" prepare "${inputs[@]}" --output "$out/prepared/val"
PYTHONPATH=.agents/ops .venv/bin/python -m parent.local_jobs start --name meiji-val-search -- \
  bash "$run/repro.sh" val "${inputs[@]}" --output "$out"
```

準備の終了後にval探索を開始する。val完了時の `val/selection-candidate.json` を `selection.json` としてコミットすると、固定testを起動できる。新しい場所での独立再現では、valログと新しい選択候補を照合し、その実行用branchに採点前の選択ファイルをコミットして `test` を一括起動する。日時・実測コストの違いを含めて別実行として保存する。 `test` は既存のtestディレクトリへの再実行を拒否する。比較動画にはvalの保存予測を用いる。

```bash
PYTHONPATH=.agents/ops .venv/bin/python -m parent.local_jobs start --name meiji-fixed-test -- \
  bash "$run/repro.sh" test "${inputs[@]}" --output "$out"
PYTHONPATH=.agents/ops .venv/bin/python -m parent.local_jobs start --name meiji-review-clips -- \
  bash "$run/repro.sh" review "${inputs[@]}" --output "$out"
bash "$run/repro.sh" record --output "$out" --record-dir "$out/recorded-tables"
```

費用は各条件を別プロセスで実行し、各cameraの選択と全4viewの三角測量のCPU時間をclip・source frameあたりで集計する。4foldとイベント規則のCPU時間、プロセス最大RSSを別に記録する。検出証拠の準備は共通で、detector GPU時間は #2832 の再計測に対応する。Rのargmaxは現在フレームの保存mapから求める。Wのgateは過去の観測を使い、Wの出力には対称LOESSの未来文脈も入る。LOESSの公称窓は0.35秒。近傍が疎なときは同じ区間の最寄り8点まで用いる。Cのconsensus・turn restorationとGのclip単位のDPもオフライン。保存map自体の生成には共通のT8入力窓がある。 [LOESS仕様](../../../src/utils/geometry/temporal_smoothing.py) · [共通detectorの費用](../run-i2741-meiji-ball-evidence/gpu-resource-summary.json)
