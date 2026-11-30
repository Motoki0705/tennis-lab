# 注釈ボールの劣化に対する Auto の感度

固定した v5 の train 47本・val 11本で、C7 と同じ `analytics.point_rule.v3` の observed 境界を使う。
[事前登録](evaluation-plan.md)と[条件の格子](conditions.json)に欠測・座標誤差、比較方法、判定基準を記した。

## 再現

`BASELINE_TRACK` と `SCORE_020_TRACK` には [C7 の最終再実行](../run-i2992-auto-ball-coverage/README.md#時刻照合の修正後の再実行)の軌道を使う。
`PAIR_020_TEMPORAL_TRACK` は [C10 の比較](../run-i3029-ball-acceptance-multiview/README.md#再現)の `tracks/pair-020-temporal.npz`。
`C9_EVIDENCE` は [C9 の出力](../run-i3021-ball3d-stage-diagnosis/README.md#再現)の `frames/` を含むディレクトリ。
`S3_EXPORT` は [C7 の再生方法](../run-i2992-auto-ball-coverage/README.md#再生方法)と同じ固定 C3 oracle Auto `scope.json`。
共有環境に analytics 依存がなければ、ロック版を展開したディレクトリを `PYTHONPATH` に加える。

```bash
TENNIS_REPO="$PWD" BASELINE_TRACK="$baseline_track" SCORE_020_TRACK="$score_020_track" \
  PAIR_020_TEMPORAL_TRACK="$pair_020_temporal_track" C9_EVIDENCE="$c9_output" \
  S3_EXPORT="$s3_export" OUT=outputs/i3033-auto-ball-degradation-v1 \
  bash "$record_checkout/knowledge/runs/run-i3033-auto-ball-degradation/repro.sh" --workers 4
```

実装 checkout から実行する。実行は入力と事前登録を照合し、ボールを置き換えて Auto を再生する。
`--controls-only` と別の `OUT` を指定すると、先行実験と同じ対照4条件を全58本で再生して保存値と照合できる。
`report.json` はコードと入力の版、格子、split 別の採点と被覆を記録する。
`per-clip.json` はクリップごとの採点と保留理由を記録する。
CSV を作る段階で、クリップ別の証拠を合算して採点と保留理由を照合する。
