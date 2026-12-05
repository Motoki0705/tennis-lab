#3586 は親判断待ちです。現行 analytics には、`bounded_single_point` で取り込んだポイントに人手確定の勝者を適用する経路がありません。

既存の Web 開発用 DB に読み取り専用で接続し、`outcome-gt store` がポイントキーの不一致で失敗することを再現しました。`annotated_sequence` での GT 選択と、同じ取り込みに対する GT・Hybrid での指標生成も拒否されました。DB は69点中、勝者0点、終了原因あり35点でした。照合前後で既存8コンテナの状態・マウントと DB の照合対象値が一致しました。 [#3586 の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3586#issuecomment-7436709807)

固定 GT の勝者は v1・v2 ともに採点台帳と **69/69点一致**しました（A 32点、B 37点）。終了原因の人手確認は、現行の取り込みが対応する v1 では1点です。v2 には人手由来のラベルが37点あり、うち26点が `high`、1点が台帳との食い違いで保留中です。 [GT v2 の確認記録](https://github.com/Motoki0705/tennis-lab/blob/31bf96ce071a21c36cff7dc52c47c0d15123a146/knowledge/runs/run-i3494-terminal-cause-gt-v2/README.md)

1. **両要件を維持する場合の推奨案。** analytics 側に、sequence と採点台帳の点・チームを照合し、勝者と終了原因の根拠を指標と API で共有する処理を追加する範囲を承認してください。
2. **勝敗分析を先行する案。** Web 用 DB は既存の Hybrid 取り込みで人手確定の勝者を使い、`bounded_single_point` は別の取り込みとして扱います。この案には #3586 の受入条件の変更が必要です。

調査したブランチは `codex/parent-3538-issue-3586-primary`、HEAD は `31bf96ce071a21c36cff7dc52c47c0d15123a146` です。停止条件に従い、実装・DB 再構築・PR 作成・実装後の検証は未実施です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}