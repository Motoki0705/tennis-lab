#3451 の対象テストを修正し、`codex/parent-3226-issue-3451-primary` の `845dbde750e65610c1af92a48c6e19f88aa4530e` にコミットしました。

指定の CI 4 件で同じ `KeyError` を確認し、手元でも 1 ワーカー・逆順で再現しました。`clip_001` の `cam0` が公開された後に `cam1` で中断し、テストが参照していた `clip_000` にはボール検出の公開記録がありませんでした。

修正後は、進捗記録と `scene.json` から破損対象を選び、クリップ ID で失敗を照合します。生成済みの export は `overwrite` の両設定で失敗し、各試行後に `scene.json` と `annotation.json` がバイト一致することを検査します。

既定順の座標破損ケース、Ruff、mypy、pre-commit は通過しました。実行順を変えた反復、対象ファイル全件、push 前の規約テストは CPU 枠待ちです。両ジョブの成功確認後に push し、ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T171238Z_2b984ea57293_i3451-video-batch","20261203T171238Z_af65ea00db35_i3451-prepush"]}}