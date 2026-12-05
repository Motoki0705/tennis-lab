[#3615 の ready PR](https://github.com/Motoki0705/tennis-lab/pull/3615) を作成し、`Closes #3579` の連携を確認しました。

ブランチは `codex/parent-3524-issue-3579-primary`、HEAD は `b59d13c7a665c432a86cad30ff4f9112efbfbd66` です。

SceneResult v1、Clip Studio v1 台帳、v2 球注釈取込、gallery の旧人物表示を廃止しました。合意記録8に従って `gvhmr_aligned_*` を保持し、固定 V6 の `clip_000` で v2・v4 の型付き復元と index 経由の v5 読込を各356フレーム確認しました。

対象回帰589件、analytics 727件、prepush 440件、pre-commit が通りました。[PR CI は実行中です](https://github.com/Motoki0705/tennis-lab/actions/runs/47520467225)。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}