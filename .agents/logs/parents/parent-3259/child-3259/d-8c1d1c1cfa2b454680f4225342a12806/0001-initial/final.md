#3259 の G を調査し、集計スクリプト・集計表・指摘ごとの判定理由を記録専用 PR にまとめました。[PR #3354](https://github.com/Motoki0705/tennis-lab/pull/3354)

- **当初の158回中140回のmajor、481指摘を再現しました。** 対象は162 PRで、1,000行以上の区分は114/119回でした。取得後の結果、保存された旧ラウンド、旧CLIの有効結果まで含めると、212回・199 PR・562指摘です。採用465/476件は元記録から再現できず、193件の採用を読み取れた一方、286件は対応を判定できませんでした。[集計表](https://github.com/Motoki0705/tennis-lab/blob/08fc3210e309a57a36627c7cac9f445566ff8c56/knowledge/runs/run-formal-review-severity-audit-20261203/tables.md)
- **層化抽出と指定事例の39回・102指摘を再判定しました。** 現行方式は32回、深刻度と停止理由を分ける案は25回を停止します。規模・変更パスで緩和する案は、停止が必要な25回中4回を通しました。比較は保存された証拠に基づく単一判定者の再判定です。未発見の重大欠陥に対する検出力、修正工数、時間短縮は未測定です。[判定理由](https://github.com/Motoki0705/tennis-lab/blob/08fc3210e309a57a36627c7cac9f445566ff8c56/knowledge/runs/run-formal-review-severity-audit-20261203/adjudications.csv)

**部分採用を推奨します。** 人間の判断事項は、①現行のmajor一本か4段階か、②全指摘で止めるか重大指摘と重要な根拠不足で止めるか、③延期を自由文で扱うか追跡Issueに結び付けるか、の3点です。推奨は**4段階と独立した根拠不足、重大・根拠不足による停止、既存Issueを優先した延期追跡**です。まず候補判定を並行記録し、スキーマ・パーサー・親の対応記録・merge controllerを通して、重大指摘の停止、非ブロッキング指摘の通過、延期の追跡、旧形式や異常終了時の保留を検証する案を残しました。[調査報告と検証計画](https://github.com/Motoki0705/tennis-lab/blob/08fc3210e309a57a36627c7cac9f445566ff8c56/knowledge/runs/run-formal-review-severity-audit-20261203/README.md)

ブランチは `codex/parent-3259-issue-3259-survey-review`、完全HEADは `08fc3210e309a57a36627c7cac9f445566ff8c56`。元記録からの再抽出は公開データとバイト一致し、集計表の再生成、Ruff・mypy、853ノードと709再現参照の検証が通りました。同HEADの Knowledge library CI は実行中です。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47033526416)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}