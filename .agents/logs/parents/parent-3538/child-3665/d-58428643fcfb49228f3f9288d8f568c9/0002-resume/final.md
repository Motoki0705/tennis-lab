#3665 のサーブ分析を実装・pushし、`Closes #3665` 付きの ready PR を作成しました。[PR #3669](https://github.com/Motoki0705/tennis-lab/pull/3669)

デュース／アド×得点／失点の保存済み指標と、第1・第2それぞれの記録本数を表示します。PCとスマートフォンで、3D比較、WebGLなしの2D表示、キーボードでサーブを選んで該当ポイントを開く操作を確認しました。

- ブランチ `codex/parent-3538-issue-3665-primary`
- 完全HEAD `6633e2a3437defe022567e45d5784c22ffbf1eeb`
- 単体テスト165件、Playwrightの関連5件、規約テスト290件が成功。lint、型検査、デモビルド、起動テスト、pre-commitも確認済み
- 認可付きFastAPIの合成fixtureで6行・48セルを照合。実選手データでのブラウザ確認は未実施

GitHub Actionsはキューに入りました。[Tennis Web CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47601227556) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47601225639)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}