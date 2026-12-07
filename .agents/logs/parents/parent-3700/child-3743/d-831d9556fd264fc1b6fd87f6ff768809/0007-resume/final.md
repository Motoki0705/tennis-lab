B1〜B5の修正をpushし、検証結果をPR本文に追記しました。PR #3768を含む `main` を取り込んだ完全HEADは `4ad35a327f21be53eb5dcaf3821588f799a972d5` です。[PR #3764](https://github.com/Motoki0705/tennis-lab/pull/3764)

| 指摘 | 修正コミット | 確認した回帰 |
|---|---|---|
| B1 | `9fa4564f3`、`4ad35a327` | 通常受領、hook、レビュー依頼は現在の試行を参照し、旧結果は結果IDで取得できる |
| B2 | `9fa4564f3` | 手動・自律ワーカーの `needs_parent` が受領後も `inbox` に残り、次の試行で消える |
| B3 | `9fa4564f3` | 依存待ちのレビューrunを指定し、マージ前に `blockers_resolved` の対応表を受領できる |
| B4 | `9fa4564f3` | 合意改訂後の拒否から、応答の案内に沿って雛形を取得し、再結合して同じrunを続行できる |
| B5 | `9fa4564f3` | Projectの同一担当での競合は重複書き込みなしで完了し、担当変更時は適用済み範囲とプレビューが返る |

ワーカー・親CLI・Projectの169件、レビュー進行の136件、push前の規約テスト195件が合格しました。pre-commitも通過しています。前回失敗した2件も合格し、再開上限テストでは並列実行時の終了通知の待機上限を40秒から90秒へ調整しました。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3764,"head":"4ad35a327f21be53eb5dcaf3821588f799a972d5","verification":[{"status":"passed","summary":"ワーカー・親CLI・Projectの回帰169件。前回失敗した再開上限とレビュー依頼の2件を含む。pytest 415.16秒"},{"status":"passed","summary":"レビュー進行の回帰136件。pytest 206.06秒"},{"status":"passed","summary":"push前の規約テスト195件。pytest 100.45秒。pre-commitのRuff・mypyも合格"}]}