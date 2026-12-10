# 独立ドリフト計測の停止

独立ジョブ `20261208T114231Z_728e266b23db_i3786-shared-court-3clips` は、`f2ab8430c9f4fb5aead238867620e0d4959c1fd9` で試行した。対象は `clip_000`・`clip_001`・`clip_033`。既に書き出された媒体・コート候補を、元資料の受領後に記録したチェックサムと照合し、別の空の出力先で既存の共有コート準備を呼び出した。Codex呼び出しは0回だった。

| カメラ | 候補行列 | 共通行列 | 埋め込みドリフト診断が観測不能だったクリップ |
| --- | ---: | --- | --- |
| cam0 | 18 | 採用 | 0本 |
| cam1 | 20 | 採用 | `clip_001` |
| cam2 | 17 | 採用 | 3本 |
| cam3 | 19 | 採用 | 3本 |

観測不能の7組は、現行の `match_001` の埋め込み診断とフレーム番号・理由が一致した。参考試合の目録SHA-256は `d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d`。その試合の採用シーンでは、独立ドリフトを計測した結果に `warn` ポリシーを適用している。

共通行列4件の出力後、親の全スレッドと子4プロセスは futex 待ちとなった。2026-12-09 05:29（JST）のマシン停止でジョブが取消済みとなり、終了値は143、ジョブの総時間は31,598.802秒だった。

## 最小再現

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for case in 'fork cold' 'fork warm' 'spawn warm'; do
  read -r mode warm <<<"$case"
  timeout --kill-after=1s 8s .venv/bin/python knowledge/runs/run-i3786-shared-court-drift-cancelled/fork_probe.py "$mode" "$warm"
  printf '%s exit=%d\n' "$case" "$?"
done
```

| ケース | 終了値 | 観測 |
| --- | ---: | --- |
| 色変換前の `fork` | 0 | 子のスレッド設定を通過 |
| 色変換後の `fork` | 124 | `cv2.setNumThreads(1)` の直前で出力停止 |
| 色変換後の `spawn` | 0 | 子のスレッド設定を通過 |

共通コートの計測後にOpenCVのスレッドを持つプロセスからドリフトの子を起動する条件で、既定の `fork` が停止を再現した。独立ドリフトに明示した `spawn` を使う実装を [PR #3989](https://github.com/Motoki0705/tennis-lab/pull/3989) で検証する。
