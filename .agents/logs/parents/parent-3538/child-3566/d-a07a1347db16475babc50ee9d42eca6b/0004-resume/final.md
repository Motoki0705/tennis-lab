PR #3581 の major 2件に対応し、`bcfe0b9db5b5f5af39377284d53f4abac692f0dc` にコミットしました。ログアウトは該当セッションを、管理 CLI の停止は全セッションを失効させます。履歴から試合画面を復元するときは、承認確認が済むまで画面を隠します。

pre-commit は通過しました。最終コミットで Python・frontend・ブラウザの検証と prepush を起動済みです。両方の成功を確認してから同じ PR へ push します。実 Google OAuth は資格情報の設定後に確認します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T110040Z_1cdbb778d051_tennis-web-auth-round1-verification","20261205T110041Z_982f7b378b51_tennis-web-auth-round1-prepush"]}}