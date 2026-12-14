[PR #4730](https://github.com/Motoki0705/tennis-lab/pull/4730) と main の全体 CI 比較ジョブを起動しました。PostgreSQL は双方とも同じ1件が失敗し、100件が合格しています。

[親の承認コメント](https://github.com/Motoki0705/tennis-lab/issues/4721#issuecomment-7669888071)を確認済みです。データ削除とタイマー変更は未実施です。

CI 比較の結果を受け取った後、Web 470クリップの1080p画像の保全と全フレーム検証、承認された範囲の削除、削除後の検証へ進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261213T094141Z_0e69099ebe5a_i4721-compare-ci-1ba8c0183"]},"pr":4730,"head":"1ba8c01836b44bc027257e25ae06315277780868","verification":[{"status":"passed","summary":"親の承認範囲と棚卸し記録7ファイルのSHA-256を確認"},{"status":"passed","summary":"PostgreSQLはPR・mainとも100件合格、同じ1件が失敗し、PR固有の失敗0件"},{"status":"not_run","summary":"全体CI比較ジョブを起動済み。結果確認後に1080p原資料の保全、承認範囲の削除、全検証と容量実測を実施"}]}