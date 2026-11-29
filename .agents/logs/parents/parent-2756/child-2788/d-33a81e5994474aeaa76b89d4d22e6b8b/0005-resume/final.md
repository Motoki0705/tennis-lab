#2798 の major 2件を修正しました。配置スキーマと画像寸法パーサーを軽量な定義元へ移し、冷起動で見つかった GVHMR・Court・イベント規則の依存も使用時に読み込む形へ変更しました。保存済みバッチ設定から標準パイプライン設定への読み込みと、標準パイプライン設定から可視化・`matplotlib.pyplot` への読み込みは、冷起動で0件でした。

境界検査は import したシンボルを定義元と照合します。`rays_configuration.py` の `PATHS_SCHEMA` を `pipeline` 経由に差し替える故障注入を拒否できました。短時間のテスト55件と Ruff・mypy は通過しました。

#2791 のマージを受けて `origin/main` に載せ替え、キャッシュ identity を再計測しました。回帰結果を受領後、同じ #2798 に push してベースを `main` に切り替えます。[回帰ログ]([local path])

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T030251Z_b343e1da3365_issue-2788-review1-regression"]}}