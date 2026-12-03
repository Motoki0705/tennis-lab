#3358 の実装を完了し、[ready PR #3363](https://github.com/Motoki0705/tennis-lab/pull/3363) を作成しました。branch は `codex/parent-3259-issue-3358-primary`、HEAD は `59f49f5a0f3d5234a02ee58064f0565fdca533d4` です。

- 独立した規約テストを CPU 1 枠・3,072 MiB に変更しました。E2E では 7 枠使用中の即時取得と、全枠使用中の待機・解放後の実行を確認しました。前景で枠が埋まっている場合は終了値 `75` で独立 job に引き渡せます。
- 同一 HEAD・同一 161 ノードで両設定とも成功しました。cgroup のピークは 1 枠で **1,976.91 MiB**、旧既定相当の 4 枠で **1,725.07 MiB** でした。
- 通常のローカル検証を変更箇所の回帰・再現に絞り、全件 CPU 検証を GitHub CI に委ねる方針と例外条件を明記しました。

回帰 109 件、文書テスト 5 件、pre-commit が通過しました。既知の選択漏れ、規約テストの失敗伝播、旧 HEAD・欠落・skip の CI 結果の拒否も確認しました。PR CI は起動済みで、完了確認と正式レビューは親のレビュー進行に引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}