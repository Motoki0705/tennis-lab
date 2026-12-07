#3702 の ready PR を作成し、`Closes #3702` と完全なHEADを確認しました。 [PR #3705](https://github.com/Motoki0705/tennis-lab/pull/3705)

- ブランチ `codex/parent-3700-issue-3702-primary`、HEAD `ae39e590a4532babdd747992470da6fea750fadb`
- 保存済みの `ci_wait` は読み取り時に `gate_wait` へ変換し、`merge-status` に変換元を表示します。親待ちの再開先も同じ規則で扱い、マージ済みPRは `merge-confirm` で完了できることを確認しました。
- 実 state の写し（進行302件、該当5件）に対する `runtime.verify` は、変更前が終了値3 `state_incompatible`、PRのHEADが終了値0 `passed` でした。検査前後で写し432ファイルのSHA-256が一致しました。
- 回帰テストを9ケース追加し、旧候補で今回の欠陥を検出できることを確認しました。pre-commit と push 前の規約テスト235件が合格しました。

マージ後の世代有効化の確認は親の担当です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}