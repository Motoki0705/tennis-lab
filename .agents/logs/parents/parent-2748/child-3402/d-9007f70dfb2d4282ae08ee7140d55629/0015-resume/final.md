{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3427,
  "outcome": "repaired",
  "head_sha": "102396bab5b062593219ce51a4154867db42b2e5",
  "summary": "進捗JSONのキー順に依存していたテストを修正した。失敗したボール検出ノードのクリップが failed、もう一方が blocked と記録されることを、クリップIDで照合する。PR本文に検証結果を追記し、修正をpushした。",
  "verification": [
    "共有モデルの読込失敗と中断・再開の対象テスト4件が58.41秒で通過した。",
    "前回検証済みHEADからの差分で選択したpush前規約テスト4件が67.34秒で通過した。",
    "pre-commitのruff・mypyとgit diff --checkが通過した。",
    "全件CPUテストはGitHub CIに委ねた。修正HEADのCI結果は未確認。"
  ],
  "parent_request": null
}