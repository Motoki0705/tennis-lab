{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 2874,
  "outcome": "repaired",
  "head_sha": "9f68aced0761b03e53ffc9d80ad58de6f269c676",
  "summary": "掲示板E2Eの起動確認がサーバーと排他ロックを奪い合う競合を修正した。サーバー自身がロックを取得した時点でテストへ通知し、二重起動の拒否と引き継ぎ時の終了を引き続き検証する。同じPRのブランチへpushし、リモートHEADとの一致を確認した。",
  "verification": [
    "旧テストの起動確認が先にロックを取得する状況を再現し、サーバーが二重起動として拒否されることを確認した。",
    "関連pytest 5件が4.44秒で通過した。",
    "pre-commitのRuffとmypy、git diff --checkが通過した。",
    "repro.sh verifyで24ファイルのSHA-256が一致した。",
    "push後のGitHub CIの完了確認は呼出側CLIへ引き継いだ。"
  ],
  "parent_request": null
}