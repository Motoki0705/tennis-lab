{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 2970,
  "outcome": "needs_parent",
  "head_sha": "1a90df60f59e591e7d6ed1c67bdb46f4f45afcc9",
  "summary": "CIの失敗は共有memory公開CLIのSIGTERMテスト1件です。対象コードとテストはmainとバイト一致します。診断では、Git子プロセスの起動後、Popenの初期化が返る前にSIGTERMを受けると、子プロセスが残り、CIと同じアサーションで失敗することを再現しました。CI実行時のシグナル到達位置は未確定です。",
  "verification": [
    "CIログ全文を確認しました。CPU shard 0は1件失敗、2,431件成功、1件skipです。LintとPostgreSQL analytics結合は成功しました。",
    "失敗したテストを通常実行で1回、診断用の反復で12回実行し、すべて成功しました。Git子プロセス起動直後に待機を挿入した診断では同じ失敗を再現し、残った子プロセスを回収しました。",
    "追跡ファイルに変更はありません。pre-commit、commit、push、CI再実行は未実施です。"
  ],
  "parent_request": "現HEADの失敗ジョブを `gh run rerun 46356206986 --failed` で再実行してください。再現した共有memory公開CLIの終了処理は #2937 のanalyticsとは独立しているため、恒久修正は別Issue・別PRに割り当ててください。"
}