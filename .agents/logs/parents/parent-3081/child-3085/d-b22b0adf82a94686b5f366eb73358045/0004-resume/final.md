正式レビューの major 3 件を修正し、同じ ready PR に push しました。[PR #3120](https://github.com/Motoki0705/tennis-lab/pull/3120)

ブランチは `codex/parent-3081-issue-3085-primary`、HEAD は `d6f0cc9b5b44128d15af1a5ab11c0a136ee2c299` です。

- **隔離ビルド** `261c50c52` でビルド依存のバージョンと SHA-256 を固定しました。ハッシュ不一致で実際にビルドが拒否され、実機の通常ルートでは再構築が **62 秒**で成功しました。
- **外部ツールのキャッシュ** `a704e263f` で検証済みファイルを原子的に公開し、リンクの拒否と中断後の再実行をテストしました。初回の実機試行で発生した GnuPG の後片付けエラーは `d6f0cc9b5` で解消しました。
- **ジョブ環境** `261c50c52` で成果物の SHA-256 を照合します。実機の試験ルートで rclone の欠落と CUDA 拡張の破損を拒否し、試験ルートを削除しました。

LSF ジョブ 3429 は **37 秒・終了値 0** で、A100 上の FP32・BF16 行列積と両 CUDA 拡張の import が通りました。[実機ログ](https://github.com/Motoki0705/tennis-lab/issues/3085#issuecomment-7314713126)

対象 pytest 24 件、pre-commit、最終 HEAD の規約テスト 178 件が通過しました。GitHub CI は実行中です。[CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46670677430)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}