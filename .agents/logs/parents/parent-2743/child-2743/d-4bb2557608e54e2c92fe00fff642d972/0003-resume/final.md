表示経路の追診を完了し、記録専用の [PR #2836](https://github.com/Motoki0705/tennis-lab/pull/2836) を作成しました。変更範囲はknowledgeです。

- **renderer**　validation全11 clipで、保存メッシュが有効な35,677 player-frameすべてが描画に渡り、マスクによる追加消失は0件でした。±π境界252件と急変候補12件で、描画変換は保存回転と一致しました。clip 024 P3のf248→249では、保存yawの数値差359.79°に対して身体の回転は0.34°でした。
- **Blender export**　既定の頂点補間は29区間・105 frameを埋め、身体区間や対応の曖昧性でD0が除外した5区間・19 frameも補間しました。clip 024 P1のf229では、端点間の身体回転差151.36°を跨いで、メッシュ辺長の中央値が端点基準の**59.5%**に縮みました。PC2を読み戻し、補間上限0では同じframeが欠落のまま保持されることを確認しました。 [PC2の3コマ比較](https://github.com/Motoki0705/tennis-lab/blob/db462cb8736fed46d53509a1f5b613c1c897d8b7/outputs/i2743-d0-display/frames/clip_024-pc2-gap.png)
- **player viewと元FPS**　player viewは代表44 player-frameの有効43・欠落1を保持しました。GVHMRの48区間を元frameの時刻でSLERPすると、保存済みの全有効poseと回転が一致しました。 [追診の詳細と再現手順](https://github.com/Motoki0705/tennis-lab/blob/db462cb8736fed46d53509a1f5b613c1c897d8b7/knowledge/runs/run-i2743-player-motion-d0/display.md)

[固定評価manifest](https://github.com/Motoki0705/tennis-lab/blob/db462cb8736fed46d53509a1f5b613c1c897d8b7/knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json) のSHA-256は `6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609` です。

ブランチ `codex/parent-2743-issue-2743-primary`、HEAD `db462cb8736fed46d53509a1f5b613c1c897d8b7`。このHEADで実行記録を照合し、既存pytest 6件、Ruff、knowledge検証が通過しました。PR本文の実行証拠も同じHEADです。Blender本体の描画は未検証で、GitHubのKnowledge CIは進行中です。 [実行証拠](https://github.com/Motoki0705/tennis-lab/blob/db462cb8736fed46d53509a1f5b613c1c897d8b7/knowledge/runs/run-i2743-player-motion-d0/display-execution.json)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}