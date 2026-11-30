# v5 の判定区間におけるボール観測の欠落

[事前登録](evaluation-plan.md) は記録ブランチの
`58376777cd2f20adccf22d7c4dfb0d0d0aba3fe1` で固定した。

## 再現

実装ブランチの `9c9afdc810be21c355d3b7ddee3869791a912467` から実行する。
入力には [C7 の再現手順](../run-i2992-auto-ball-coverage/README.md#再生方法) と
[固定入力の記録](../run-i2992-auto-ball-coverage/train-val-summary.json) にある
全長チャンク検出、固定校正、C3 の `scope.json`、固定 Refiner を指定する。
C7 の最終再実行の `tracks/baseline.npz` を現行設定の実観測軌道に使う。
依存が共有環境に未導入の場合は、固定した analytics 依存ディレクトリを `PYTHONPATH` に渡す。

```bash
TENNIS_REPO="$PWD" DETECTOR_RUN="$detector_run" ALIGNMENT="$aligned_cameras" \
  REFINER_CHECKPOINT="$refiner_checkpoint" BASELINE_TRACK="$baseline_track" \
  S3_EXPORT="$s3_export" OUT=outputs/i3021-stage-diagnosis-v1 \
  bash "$record_checkout/knowledge/runs/run-i3021-ball3d-stage-diagnosis/repro.sh"
```

`report.json` が入力とコードの版、時刻照合、区間別集計、工程の判定を記録する。
`frames/` には区間の和集合について、クリップ内フレーム、チャンクとフレームの索引、
カメラごとの参照座標と出所、候補・受理マスク、3D位置誤差と欠落工程を保存する。
参照座標がある視点と同時刻の検出証拠だけを集計する。

## 時刻照合の事前確認

58本で C7 の着地まで70区間、返球まで59区間を再現した。
`video_000/clip_015` のフレーム587は所属チャンクの終端の約2.287 ms前にあり、
最後に保存されたフレームから0.863フレーム離れていた。
事前登録で指定した C7 の照合規則に従い、
該当フレームは区間のフレーム数に含め、検出器の工程別の分母から除き、
`unmatched_detector_frames` として記録する。
