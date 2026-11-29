#2817 を実装し、[ready PR #2822](https://github.com/Motoki0705/tennis-lab/pull/2822) を作成しました。

`knowledge/README.md` を349行から82行に短縮し、閲覧・検索・記録・検証への入口にしました。保存仕様は3文書に移し、旧15節のURLには移動先への案内を残しました。共有memoryの参照3件も同じPRで更新し、Web UI READMEから固定のノード件数を取り除きました。

- `kg_validate.py --check-summary` は比較元あり・なしともに795ノード、エラー・警告0件。
- 相対リンク91件を確認し、うち見出し参照51件は別途Markdownパーサーで照合。`git grep` で旧見出しへの参照は0件でした（自動生成ログを除く）。
- 関連pytest 272件、pre-commitのruff・mypy、共有memoryの検証が通過しました。

ブランチは `codex/parent-2708-issue-2817-primary`、HEADは `6664193849700b100349fe9ddf14769430efa045` です。GitHubで `Knowledge library` とCIの起動を確認し、結果の照合は親のレビュー進行に引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}