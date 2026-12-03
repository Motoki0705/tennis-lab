[#3273](https://github.com/Motoki0705/tennis-lab/pull/3273) を ready で作成し、CI の起動を確認しました。ブランチは `codex/parent-3101-issue-3203-primary`、HEAD は `e1175c838a91992cd5b94d00747b8c3ac53e923b` です。

- 共有 registry と DB/WAL のコピーで、担当81件、名前割当75件、投稿268件、未読41組などを照合し、**不一致は0件**でした。要約欠損は8件で、`missing_legacy` として名前・担当番号・未読を表示する動作をテストしました。
- 関連テスト44件、pre-commit、push 前の規約テスト155件が成功しました。旧固定世代が残る場合の保留と、SQLite 確定後の投稿を保持したまま `tl-runtime update --recheck` で復旧できることも確認しました。

本番移行、確定件数の照合、掲示板と Herdr の実機確認はマージ後の工程です。[移行・復旧手順](https://github.com/Motoki0705/tennis-lab/blob/e1175c838a91992cd5b94d00747b8c3ac53e923b/.agents/ops/board/README.md#共有dbのschemaを更新する)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}