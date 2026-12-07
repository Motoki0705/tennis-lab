`s3_court_pairs.v2` を実装し、コミット `bc2f9a963cbc9d4105fd1b72c1d0849660a25f39` にまとめました。同じ4人が同じコート側にいる短い欠落を接続し、補ったフレーム範囲を保存します。上限は train の分布から0.25秒とし、前後の位置から12 m/sでネットまで往復できる場合は保留します。

専用DBコピー `tennis-lab-3714-3801-v6` の reviewed_sequence では、保留が **165件 → 93件（44%減）**、半開区間で数えた保留フレームが **788 → 568** になりました。回帰895件、push前の規約テスト425件、Ruff、mypy はすべて通過しました。

V6 の train・val のGT照合、Auto の再生成、両構成の台帳・統計差分は独立ジョブで計測中です。結果を照合してから実装PRと記録専用PRを提出します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T160109Z_943b4ae6eb4a_issue-3801-v6"]},"pr":null,"head":"bc2f9a963cbc9d4105fd1b72c1d0849660a25f39","verification":[{"status":"passed","summary":"回帰895件とpush前の規約テスト425件、Ruff、mypyに合格"},{"status":"passed","summary":"reviewed_sequenceの保留165→93件、788→568フレームを専用DBコピーで確認"}]}