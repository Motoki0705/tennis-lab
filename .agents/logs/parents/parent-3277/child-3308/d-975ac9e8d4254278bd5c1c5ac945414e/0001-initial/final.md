E004を `codex/parent-3277-issue-3308-e004` の `fc8411715f2ed1eedbbe41b8f1ee80c234811732` にコミットしました。開始commitは `0bc1cec7d843ad0b8a50dd12adebf127dd4b0989` です。CPUテスト89件とpre-commitが通りました。

保存区間は上流の選択区間と一致しました。末尾16件は約30 fpsのサンプル格子の外にあり、継ぎ目8件のうち2件は最寄りの保存frameから3 frame離れていました。E001の24件のうち、距離条件を満たすのは22件です。両区間の端点から等距離の場合は保持元が一意に定まらないため、対象外にしました。 [境界調査](https://github.com/Motoki0705/tennis-lab/blob/fc8411715f2ed1eedbbe41b8f1ee80c234811732/outputs/e004/test-plan.md)

`gvhmr_boundary_hold=true` で端点のpose・βを使い、観測からrootとyawを求めます。validation 11クリップの基準再生・候補再生・採点・回収frame診断をCPUジョブに登録しました。現在はローカル資源の空き待ちで、採点結果は未取得です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T031532Z_d4c840b37d2b_e004-val-body-placement"]}}