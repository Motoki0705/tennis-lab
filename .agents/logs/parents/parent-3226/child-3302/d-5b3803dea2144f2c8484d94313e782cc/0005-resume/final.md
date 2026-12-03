`triangulate_points` の有限差分ヤコビアンを解析式に置き換え、ready PR を作成しました。 [PR #3319](https://github.com/Motoki0705/tennis-lab/pull/3319)

- Branch `codex/parent-3226-issue-3302-primary`
- HEAD `f25e0516d59cf9066cc3d3ea2b9053930097bbe1`

固定7本・5,376フレームで、有効 mask・inlier・棄却理由・選手 ID は完全一致しました。最大座標差は三角測量 **0.983 µm**、標準 S1 配置 **0.046029 mm**、標準 scene **0.122238 mm**、多視点の配置・scene **0 mm** でした。三角測量の 1 µm 基準と、改定後の下流 1 mm 基準を満たしています。ボール再構成・BLCS・ball3d の代表入力も基準内でした。

| 固定7本の三角測量 | 有限差分 | 解析式 | 短縮 |
|---|---:|---:|---:|
| 主スレッド CPU | 778.486秒 | 597.332秒 | 23.3% |
| Wall | 780.248秒 | 600.086秒 | 23.1% |

関連 pytest 59件、push 前の規約試験163件、Ruff・mypy が成功しました。PR CI は実行中です。 [CI 実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47011504872)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}