表示の調整4点を同じブランチ `codex/parent-3723-issue-3736-primary` にpushしました。レビュー対象のHEADは `0bb823b83c0f021ab2bf139fb0029fcd81b6616a` です。 [PR #3756](https://github.com/Motoki0705/tennis-lab/pull/3756)

- 一覧には表示できる最新の行動と時刻を出し、それより新しい非表示・未取得の件数を添えます。子は最新の発言を優先し、表示できない場合は発言とサマリーが混在する公開履歴を使います。
- 行動は先頭の本文段落を読みやすい1行に整え、詳細には公開要約の原文を表示します。
- 作業中の親と実行中の子がいる親を先頭に、確認待ちの親と要対応の子がいる親をその次に並べます。件数から開く一覧は親名とIssue番号でまとめました。

Chromiumを含む回帰テスト29件、push前の規約テスト194件、pre-commitが通りました。テスト用画像4枚を更新し、既存の実データ画像では状態のコピーにより子65件中50件が「状態不明」だったことをPRに記録しました。実データの再撮影は親の工程です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3756,"head":"0bb823b83c0f021ab2bf139fb0029fcd81b6616a","verification":[{"status":"passed","summary":"Chromiumを含む掲示板Web回帰29件が31.34秒で合格。行動と時刻の選択、原文保持、親の優先順位、親別の展開と更新後の表示保持を確認"},{"status":"passed","summary":"同一HEADでpush前の規約テスト194件が76.32秒で終了値0。pre-commitのRuff・mypyも合格"},{"status":"passed","summary":"テスト用画像4枚を更新し、実データ画像に対する状態コピーの影響をPR本文に記録。push後にPRのHEADとレビュー可能な状態を照合"}]}