micro-batch 2 は、評価優先の投入条件を満たす空きが 2 時間得られず、終了値 75 で停止しました。LSF 未投入で、この条件の GPU 消費は 0 です。確認時は LSF 3513 が RUN、3515 が PEND でした。 [停止記録](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7404840707)

計測済みの基準は micro-batch 1 の **57.92 秒／更新、738.73 token／秒、ピーク 61,529 MiB** です。最速構成の選定には後続の比較が必要です。評価ジョブの終了後、再開する時機を指定してください。HEAD は `38022b9d39c583a2115ff92f8e03e9ab80aae66b` です。 [PR #3452](https://github.com/Motoki0705/tennis-lab/pull/3452)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}