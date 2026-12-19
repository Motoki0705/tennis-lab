[PR #4787](https://github.com/Motoki0705/tennis-lab/pull/4787) を ready で作成しました。

- 最善推定の保留は **102 → 45セル**。strict は108セルすべて一致。
- 両モードの `verify_match` が合格。位置1,580行と全3,412セルを照合。
- 推定根拠72件を確認し、対象外の14点と3行は保留を維持。
- prepush は289件合格、499.18秒。検証用DBは削除済み。

既存DBには位置用のマイグレーション `0019_position_support` が必要です。広範囲のpytestで失敗した2件は、変更前との比較ジョブを起動しました。結果受領後にPRへ追記します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261219T145556Z_3b556f6c8194_tl4780-cli-comparison"]},"pr":4787,"head":"3dced4bc4040eda6690c1f7d0990b7aa5cf6669b","verification":[{"status":"passed","summary":"match_001の最善推定の保留102→45、strict全108セル一致。保存済みの帳票と調査IDで補助監査を完了"},{"status":"passed","summary":"両モードのverify_matchで各3412セルと位置1580行が一致"},{"status":"passed","summary":"pre-commitのRuff・mypyおよびprepush 289件合格。追加の型検査は既存14件から増減なし"},{"status":"failed","summary":"広範囲のpytestは1239件合格、2件失敗。並列処理のタイムアウトとCLI警告の出力不一致を直列・変更前比較で確認中"}]}