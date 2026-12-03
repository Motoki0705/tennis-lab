E005 と E007 を統合し、`codex/parent-3277-issue-3308-e008` の `849cdea7e6d973dab28ce6278d59cf8aaeead43b` に固定しました。E005 の向き判定は通常ゲートを通った保存区間の行を基準にし、E007 の保持行にも外れ視点を除く際の向き判定を適用します。

関連 pytest 142件が15.38秒で通過し、変更7ファイルの Ruff と mypy も通過しました。比較元36,380 player-frameを照合し、E005 の回収68行と E007 の回収22行に重複がないことを確認しました。

validation 11 clip のCPUジョブを起動しました。候補の採点、両機能を無効にしたときのバイト一致、全行の加法性、回収行の品質は結果を受け取って集計します。 [実行記録](https://github.com/Motoki0705/tennis-lab/blob/849cdea7e6d973dab28ce6278d59cf8aaeead43b/outputs/e008/E008.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T043818Z_e73ab5252859_e008-val-combined-placement"]}}