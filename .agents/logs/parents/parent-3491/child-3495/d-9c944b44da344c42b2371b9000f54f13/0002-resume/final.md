E010 の初回計測は3ジョブとも終了値1でした。頑健半径の実装は `abda0e3b1efb6575ebbc18a7e90877e8b504baf2` にあります。

- 主評価では、出力検査がクリップIDの一部を照合に使い、train の観測根拠を拒否しました。完全なIDで照合するよう修正し、無介入の現行モードで推定・観測根拠の生成・固定採点まで確認しました。
- C20 では、パスリゾルバがシンボリックリンク経由のデータルートを拒否しました。固定 CLI と同じパス解決を適用し、終端条件ありのサーブ試行欠落（弱・seed 42）で採点と出力検査まで確認しました。

固定条件で主評価と C20 の3ジョブを各1回再投入する承認が必要です。全条件の結果、`compare`、push は保留中です。[停止原因・復旧確認・SHA-256](https://github.com/Motoki0705/tennis-lab/blob/abda0e3b1efb6575ebbc18a7e90877e8b504baf2/outputs/e010/recovery.md)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}