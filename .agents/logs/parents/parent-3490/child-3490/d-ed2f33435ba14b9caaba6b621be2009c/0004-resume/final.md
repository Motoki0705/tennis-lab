RSS 増加の主因は、CPython のアロケータが空き領域を保持することでした。通常再生の終了時 RSS は初回の 1,265,316 KiB から10回目で +5.91%、20回目で +8.57% となり、20回目まで増加が続きました。この間、CPython のアリーナは363から492へ増え、未使用プールは約125 MiB 増えました。割り当て済みブロックの増加は約0.5 MiBでした。 [通常再生20回の記録](https://github.com/Motoki0705/tennis-lab/blob/3380b83b303e6e908d44f5c5154cc32ae22e89a6/outputs/i3490/c23-untrimmed-twenty-summary.json)

GC 後の追跡対象は初回から10回目で18個、20回目で28個増えました。`tracemalloc` の差はそれぞれ37,507 B、58,770 Bで、traceback 別の上位20件を保存しました。glibc のアリーナは全測定で1個でした。 [ヒープ診断の記録](https://github.com/Motoki0705/tennis-lab/blob/3380b83b303e6e908d44f5c5154cc32ae22e89a6/outputs/i3490/c23-heap-profile-summary.json)

対処の効果を比較するため、トレーサーなしで `malloc_trim(0)` 単独と `PYTHONMALLOC=malloc` 併用を各10回計測するジョブを起動しました。HEAD は `3380b83b303e6e908d44f5c5154cc32ae22e89a6`、追加の製品修正は0回です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T135831Z_480af9dc8cac_i3490-c23-trim-only","20261204T135831Z_8d9a0c1697bb_i3490-c23-system-malloc-trim"]}}