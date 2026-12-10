#3705 の修正を `codex/parent-3700-issue-3702-primary` にコミットしました。新しいHEADは `34196c32d33e85e74cb94240ccc1a53d69be738e` です。 [PR #3705](https://github.com/Motoki0705/tennis-lab/pull/3705)

- `merge-confirm` で、クローズ対象Issueのない記録専用PRを保存済みの受入証拠とマージ結果に照合し、元の進行を引き継いで完了できるようにしました。
- 修正前の拒否を回帰テストで再現しました。修正後は、PRの予約記録の有無にかかわらず正しいマージを確認し、`main` にないコミットを拒否できました。実際の #2829 も、写しとGitHubの読み取り結果で `d648f56c911a523e465aa224d767ef00ebb12e95` を照合しました。
- 新HEADの `runtime.verify` は実 state の写しで終了値0 `passed`。写し432ファイルのSHA-256が一致し、pre-commitも通過しました。

push前の規約テストを独立ジョブに投入しました。合格を確認してから同じPRへpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T073332Z_e4b037c59ec3_prepush"]}}