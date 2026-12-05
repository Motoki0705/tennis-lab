正式レビューの major 2件を修正し、同じ [ready PR #3615](https://github.com/Motoki0705/tennis-lab/pull/3615) に push しました。ブランチは `codex/parent-3524-issue-3579-primary`、HEAD は `00edac64dbe8c22d1a0059f407708793ca7b0cce` です。

- 旧選別 v2 を含む index でも人物対応の主図を描画し、距離比較の補助図だけを「利用不可」と表示します。
- 球座標のカメラ軸を意図的に反転させ、NPZ の保存値、読込値、Blender の再投影検査で検出できることを確認しました。

対象回帰202件、analytics 727件、prepush 440件、pre-commit が通りました。固定 V6 の読込も再確認し、証拠をPR本文に追記しました。[新HEADのCIは実行中です](https://github.com/Motoki0705/tennis-lab/actions/runs/47524146474)。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}