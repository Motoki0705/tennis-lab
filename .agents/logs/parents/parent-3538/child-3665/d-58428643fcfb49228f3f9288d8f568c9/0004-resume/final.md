正式レビューの3件に対応し、同じブランチ `codex/parent-3538-issue-3665-primary` へ push しました。修正HEADは `647782155ec9b96ef613b4723292c0a80c89d687` です。検証結果をPR本文に追記しました。[PR #3669](https://github.com/Motoki0705/tennis-lab/pull/3669)

- 統計カードの主表示を平均球速に絞り、第1・第2・番号不明の本数と参考値の注記を詳細へ移しました。
- 各指標から条件に合うサーブのポイントを開けるようにしました。PCとスマートフォンで、軌道が欠測したワイドサーブからポイント19への遷移を確認しました。
- 試合画面と開発用ページでデモのサーブ行と軌道を共通化し、描画上限は専用のテストデータで検証しました。

単体テスト166件、Playwrightの関連12件、規約テスト290件が成功しました。lint、型検査、デモビルド、起動テスト、pre-commitも確認済みです。認可付きAPIの合成fixtureを再照合しました。実選手データでのブラウザ確認は未実施です。

修正HEADのCIは実行中です。[Tennis Web CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47604094795) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47604094805)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}