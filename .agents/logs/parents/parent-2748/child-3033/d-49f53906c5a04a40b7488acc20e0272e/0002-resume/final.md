初回の計測は、Auto に試合形式の文字列を渡す箇所で設定オブジェクトを渡して停止しました。修正後は全58本で対照4条件を再生し、train・val・合算の12集計が C7・C10 の保存値と一致しました。関連テスト8件、Ruff、mypy、knowledge 検査も通過しました。

事前登録どおりの116条件を CPU で再起動しました。全条件の集計と判定を保つ目安は、ジョブ結果の受領後に記録します。実装 HEAD は `67255fc64d57c91f9b53caa1a09aaf9ad7f36c82`、再計測時の記録 HEAD は `6990b4f6f68ad39c4e2200893b9c647e83fd9fa3` です。[記録 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46539613594)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T234647Z_515c484a280a_i3033-auto-ball-degradation-v2"]}}