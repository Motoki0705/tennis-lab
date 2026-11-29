ボール2D観測の `current`・`wasb`・`tracklet_dp` 切替、K=1/8、方向転換遷移の切替を実装しました。既定は `current` です。schema v5に候補の出自・選択順位・採否理由・LOESS前座標を保存し、補間点は三角測量の実観測から除外します。[ready PR #2826](https://github.com/Motoki0705/tennis-lab/pull/2826)

- Branch `codex/parent-2741-issue-2741-primary`
- HEAD `f20ea82f91428f436113c268da864351138da5f7`
- pytest 20件とpre-commitが通過。Meiji-4cam `clip_037` の4カメラで `current` の座標・confidence・観測マスク・平滑化診断が保存済みv4と完全一致しました。
- W1/W8/G1/G8/G8-contは同じ検出証拠で完走し、保存・再読込できました。このクリップでの候補再選択は0件で、下位候補への回復は合成系列で確認しました。

PRのCIは実行中です。val探索、固定test比較、4fold LOCOは後段の検証です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}