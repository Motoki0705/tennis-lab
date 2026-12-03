ready PRを作成し、CIの起動を確認しました。 [PR #3325](https://github.com/Motoki0705/tennis-lab/pull/3325) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47013645112)

- ブランチ `codex/parent-3226-issue-3301-primary`
- HEAD `fa62a65feffb485363661a06a367086d7e2fd464`
- 関連テスト133件、規約テスト286件、pre-commitのRuff・mypyが通過しました。

`clip_037` のウォームアップ後の追試では、モデル処理時間の中央値がDINOで37.8%、ViTPoseで23.0%短縮しました。実バッチの形状・順序、全39ノードの307配列、scene NPZ本体はバイト一致しました。

配置ソルバの計時に由来する3ノードのartifact ID差は、変更前の同一HEADでも再現し、PRに記録しました。初回の全クリップ処理は965.9秒から1,048.3秒に延びており、固定7本の統合E2E比較は #3304 に残ります。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}