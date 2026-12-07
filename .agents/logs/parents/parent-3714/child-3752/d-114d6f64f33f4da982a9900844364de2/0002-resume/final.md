`relax`・`reject`・`estimate` の判定群に増減はありませんでした。レビュー済みの A/B は台帳で174区間が確定し、この切り替えだけを適用した段階では明治 V6 の全10,060セルがバイト一致しました。

旧ミス率が使ったプレー継続の49接触は、両注釈系列構成で未検証の推定として読み出せました。終了原因はレビュー済み10接触、注釈系列13接触を対象ショットに紐付けました。 [#3752 の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3752#issuecomment-7483517114)

厳格読みに切り替える範囲を広げた試算では、現行統計が採用する終了原因 `other` が台帳で保留されていたため、110セルに差が出ました。現行の確定経路が採用する保存済みの値を台帳に反映し、全セル比較・再監査・回帰テストを投入しました。短時間のテスト71件と pre-commit は通過済みです。

ローカル HEAD は `63781c24b76bd7eb8ef9a7d7b138066956f122d8` です。検証結果の確認後に実用集計の置換、前後差分、両PRの作成が残っています。 [再開記録](https://github.com/Motoki0705/tennis-lab/blob/63781c24b76bd7eb8ef9a7d7b138066956f122d8/outputs/issue-3752/continuation.md)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T132711Z_b69d8c194644_issue-3752-production-strict-v6","20261207T132711Z_0e33200126b6_issue-3752-production-ledger-audit","20261207T132711Z_ac2aa08cfbb1_issue-3752-strict-ledger-regression"]},"pr":null,"head":"63781c24b76bd7eb8ef9a7d7b138066956f122d8","verification":[{"status":"passed","summary":"A/Bの台帳接続段階で明治V6の厳格統計10,060セルがバイト一致"},{"status":"passed","summary":"先行再監査で判定群の増減なし。プレー継続49接触は未検証の推定、終了原因10接触と13接触は対象ショットに紐付け済み"},{"status":"passed","summary":"短時間のテスト71件とRuff・mypyのpre-commitに合格"},{"status":"not_run","summary":"最新HEADの全セル比較・再監査・回帰は投入済みで結果待ち。実用集計の本接続と前後差分は未完了"}]}