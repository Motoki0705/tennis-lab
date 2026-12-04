{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3385,
  "outcome": "repaired",
  "head_sha": "f86ce40d2b4d522834f5560116a6067000b5f4b9",
  "summary": "CIで失敗した2件を修正し、既存PRのブランチにpushしました。CLIテストは実際のcourt-sideコンポーネントで入力不足を起こし、子プロセスから失敗理由が伝わり終了値1になることを確認します。RSSテストは子プロセスを含む合計と、計測中に終了した子の扱いを確認します。",
  "verification": [
    "CI shard 4のログと、キャンセルされたshard 7の計測記録から失敗2件を特定し、修正前に両方をローカルで再現しました。",
    "CLI・RSS・推論記録の関連試験26件が通過しました（32.15秒）。",
    "修正差分に対するpush前規約試験5件が通過しました（64.16秒）。pre-commitのRuff・mypyも通過しました。",
    "変更はテスト2ファイルです。GPU再計測とpush後のCI結果確認は未実施です。"
  ],
  "parent_request": null
}