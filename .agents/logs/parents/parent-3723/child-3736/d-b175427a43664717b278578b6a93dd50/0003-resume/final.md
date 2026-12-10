4点の修正を `0bb823b83c0f021ab2bf139fb0029fcd81b6616a` にまとめました。表示できる最新の行動とその時刻を出し、後続の非表示・未取得件数を添えます。一覧では先頭の本文段落を整え、詳細では原文を読めます。実行中・要対応の子がいる親を上位にし、件数から開く一覧には親名と番号を付けました。

Chromiumを含む29件が31.34秒で合格し、pre-commitも通りました。テスト用画像4枚を更新し、実データ画像では状態のコピーにより子65件中50件が「状態不明」だったことを[PR #3756](https://github.com/Motoki0705/tennis-lab/pull/3756)に追記しました。実データの再撮影は親の工程です。

push前の規約テストを独立ジョブに投入しました。成功を確認して同じPRへpushします。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T124637Z_9d656612f559_now-list-prepush"]},"pr":null,"head":"0bb823b83c0f021ab2bf139fb0029fcd81b6616a","verification":[{"status":"passed","summary":"Chromiumを含む掲示板Web回帰29件が31.34秒で合格。行動と時刻の選択、原文保持、親の順序と展開見出し、10秒更新後の表示保持を確認"},{"status":"passed","summary":"最新1件だけを使う変異を仮想時計テストが検出し、復元後に合格。pre-commitのRuffとmypyも合格"}]}