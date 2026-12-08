初回の実データ実行は `match_001` の2クリップを切り出し、共有コートの候補収集で停止しました。終了値は1で、Codexの呼び出しは0回でした。経過は [Issue #3786](https://github.com/Motoki0705/tennis-lab/issues/3786) に記録しました。

修正版 `33522df18fed688e51cae4e6dd20cf3abc92b1ad` では、各切り出し領域の推定行列、単独検出での採否、映像のハッシュを共有コート推定に渡します。関連テスト25件とpre-commitが通りました。初回実行の記録も別ブランチにコミットし、knowledgeの検証でエラー・警告ともに0件でした。

共有コートの採用条件に合わせて `clip_033` を加え、3クリップの切り出し計画が既存出力と一致することを確認しました。独立ジョブ2件の合格後、修正版を [PR #3989](https://github.com/Motoki0705/tennis-lab/pull/3989) にpushし、別の出力先で再生成、Codex注釈、目録・形式・既存注釈の比較を行います。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T110307Z_28d9c88729be_i3786-court-seeds-prepush","20261208T110307Z_6023e2d19303_i3786-court-seeds-regression"]},"pr":3989,"head":"47ea97534d2ac099f174eb6cc90a7a1951aa604e","verification":[{"status":"failed","summary":"PR HEADの初回実データ実行は2クリップを切り出した後、court_seedsで終了値1。Codex呼び出しは0回"},{"status":"passed","summary":"ローカル修正版33522df18の関連テスト25件とpre-commitに合格。実データ3クリップの切り出し計画も既存出力と一致"},{"status":"passed","summary":"初回実行の記録を別ブランチにコミットし、knowledge検証でエラー・警告ともに0件"},{"status":"not_run","summary":"修正版の実データ再構成、Codex注釈、目録・形式・既存注釈の比較は独立ジョブ2件の結果待ち"}]}