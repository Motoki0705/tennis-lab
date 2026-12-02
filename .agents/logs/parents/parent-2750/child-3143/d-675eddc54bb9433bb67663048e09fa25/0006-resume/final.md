正式レビュー round 1のmajor 5件を修正し、同じready PRへpushしました。PR本文に修正内容と検証結果を追記し、新HEADでCIが起動したことを確認しました。 [PR #3189](https://github.com/Motoki0705/tennis-lab/pull/3189)

ブランチは `codex/parent-2750-issue-3143-primary`、HEADは `c3fadda73a569e65e7ff4da79e0a5609bb01a912` です。

| 指摘 | 修正と検証 |
| --- | --- |
| robotsの拡張行 | 標準ルールのグループを保持し、判定が食い違う場合は保留。`test_collect_stops_on_disallow_or_uninterpretable_robots` で本文GETの停止と台帳記録を確認。 |
| 待機時間 | 適用される最長の間隔を採用。`test_robots_specific_exception_and_persistent_host_interval` と `test_retry_after_prevents_another_request_to_the_host` で60秒と90秒の境界を確認。 |
| 個人利用限定 | リクエスト前に除外し、World Tennis版ITF規則の扱いを設計に反映。`test_collect_quarantines_unreviewed_rights_without_request` で検証。代替資料は #3145 で選定。 |
| 並行取得 | 台帳確認から保存まで直列化。`test_concurrent_collectors_fetch_the_same_source_once` で本文GETが1回になることを確認。 |
| 退避済みの版 | 作成と再開を分け、退避後はhydrateを要求。`test_storage_tier_sees_only_metadata_version` で台帳の再作成防止と復元後の原文照合を確認。 |

規約テスト425件（255.57秒）、関連pytest 49件（3.98秒）、pre-commit、`uv lock --check` が通過しました。保存済み4資料の再処理でも79区画を確認しました。CI結果と統合レビューは親へ引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}