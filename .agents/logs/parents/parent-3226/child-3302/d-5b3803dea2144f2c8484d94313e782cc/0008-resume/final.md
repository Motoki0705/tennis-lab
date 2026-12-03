レビュー対応を既存の ready PR に push しました。 [PR #3319](https://github.com/Motoki0705/tennis-lab/pull/3319)

- Branch `codex/parent-3226-issue-3302-primary`
- 修正 HEAD `a66670d74ab4aedfa56ecc1a91a4bd8996aaf7c7`

回帰試験を4ケース追加しました。負の深度になる例では両版が点を棄却し、解析版が `BEHIND_CAMERA` を返すことを確認しています。PR 本文には、合成6,000点で有効 mask・inlier が全件一致したこと、棄却理由が異なった16件の内訳と許容理由、座標差の99%点 **23.294 µm** と最大 **68.992 µm** を記録しました。

関連 pytest 63件、push 前の規約試験163件（259.39秒）、Ruff・mypy が成功しました。更新後の CI は実行中です。 [CI 実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47015972867)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}