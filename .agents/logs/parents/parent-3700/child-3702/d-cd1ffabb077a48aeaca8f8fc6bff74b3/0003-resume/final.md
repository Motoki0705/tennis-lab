正式レビューのmajor指摘を修正し、同じready PRへpushしました。`Closes #3702` と新しい実行証拠を確認済みです。 [PR #3705](https://github.com/Motoki0705/tennis-lab/pull/3705)

- ブランチ `codex/parent-3700-issue-3702-primary`、HEAD `34196c32d33e85e74cb94240ccc1a53d69be738e`
- `merge-confirm` でクローズ対象Issueのない記録専用PRを確認できます。修正前の拒否を再現し、修正後は正しいマージで確認が完了し、`main` にないコミットは拒否されることを回帰2ケースで確認しました。
- 実 state の写しで `runtime.verify` は終了値0 `passed`。写し432ファイルのSHA-256が一致しました。pre-commitとpush前の規約テスト235件も合格しました（70.45秒）。

実PR #2829 はマージ結果まで読み取りで照合しました。マージ後の世代有効化の確認は親の担当です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}