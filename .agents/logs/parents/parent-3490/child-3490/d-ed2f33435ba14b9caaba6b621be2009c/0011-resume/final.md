{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3512,
  "outcome": "needs_parent",
  "head_sha": "27b1cfe7ab2fe67b37bac542a573bebcb37fe988",
  "summary": "CI で、VFR 動画窓の再生成時に MP4 の SHA-256 が不一致となり、選手同定のバッチテストではリソース採取中に一時ディレクトリが見つからず失敗しました。どちらも #3512 の変更範囲外です。失敗とローカル検証の結果を PR 本文に追記しました。",
  "verification": [
    "CI ログで CPU tests (6) の失敗2件と、集約ジョブ Python がその結果を受けて失敗したことを確認しました。",
    "両テストと関連実装に、CI の比較先 main ee860bfe5d85fa32d4570de72444bb4255bf5395 からの差分がないことを確認しました。",
    "PR HEAD で失敗した2ノードと前回の共有メモリのテストを CPU・直列で実行し、3件が25.00秒で通過しました。Knowledge library も通過しました。",
    "コード変更と追加の push はありません。GitHub CI での再現性は未確認です。"
  ],
  "parent_request": "同じ HEAD で失敗ジョブを再実行するか判断してください。同じ失敗が再現した場合は、該当テストと実装の調査を別件として扱ってください。"
}