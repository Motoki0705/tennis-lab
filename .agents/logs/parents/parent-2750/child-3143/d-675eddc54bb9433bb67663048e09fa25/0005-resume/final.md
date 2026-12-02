PR #3189の同じブランチで、major 5件を修正しました。修正HEADは `c3fadda73a569e65e7ff4da79e0a5609bb01a912` です。

- robots.txtの拡張行が標準ルールのグループを分断しないよう修正し、禁止された本文へのGETが発生せず、理由が台帳に残ることを確認しました。 [RFC 9309 §2.2.4](https://www.rfc-editor.org/rfc/rfc9309.html#section-2.2.4)
- 競合する待機指定は最も長い値を採用します。偽時計で60秒の取得間隔と、ゼロ埋めされた `Retry-After` の90秒境界を確認しました。
- 個人利用限定の資料をリクエスト前に除外し、World Tennis版ITF規則の扱いを設計正本に反映しました。 [人間の判断](https://github.com/Motoki0705/tennis-lab/issues/3145#issuecomment-7328602764)
- 並行収集では、台帳確認から保存までを出典ID単位で直列化しました。同じ出典への本文GETは1回で、ロックを無効化すると2回になることを確認しました。
- 版の作成と再開を区別し、台帳の退避後は `hydrate` を求めて停止します。空の台帳が作られず、復元後に元の原文を読めることを確認しました。

関連pytestは49件成功（3.98秒、追加8件）。pre-commit、`uv lock --check`、保存済み4資料の再処理も通過しました。push前の規約テストを実行中です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T001730Z_67786dda0410_corpus-review-prepush"]}}