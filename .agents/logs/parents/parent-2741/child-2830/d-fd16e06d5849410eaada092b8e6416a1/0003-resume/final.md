{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 2835,
  "outcome": "repaired",
  "head_sha": "94208cd1a5983fdbc1bbe32e698c6d7955546c94",
  "summary": "main を取り込み、observations.py の競合を解消しました。移動先の人物 ID モジュールを参照し、v4・v5 のボール観測を受け付ける契約を維持しました。同じ PR ブランチへ push 済みです。",
  "verification": [
    "観測マスク、人物・カメラ軸の結合、再捕捉、v5 の保存・再読込、下流接続を含む関連 pytest 23件が通過しました（8.89秒）。",
    "pre-commit の Ruff・mypy と git diff --check が通過しました。取得した最新 main とのマージに競合はありません。",
    "全件 pytest と実クリップ再生は今回未実施です。push 後の CI は呼出側 CLI に引き渡しました。"
  ],
  "parent_request": null
}