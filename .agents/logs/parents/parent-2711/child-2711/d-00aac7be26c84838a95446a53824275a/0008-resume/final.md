CIで報告された4件を修正し、同じブランチ `codex/parent-2711-issue-2711-primary` にpushしました。完全HEADは `02c7210240bce2673274dfbaaf5e3247511ceb4b` です。[PR #2851](https://github.com/Motoki0705/tennis-lab/pull/2851)

- CLI入口を `scripts/` 配下へ移してinventoryに登録し、DINOソースの解決をパス規約に合わせました。3言語のpreflightコマンドも同じ1行に揃えました。
- アーキテクチャ境界・configuration・preflight CLIの419件と、関連テスト250件が通過しました。pre-commitとシェル構文検査も通過しました。
- 独立cloneでCPU profileの維持、GPU非表示時の診断エラー、scene再実行時の追加コピー0件とCUDA拡張の再利用を確認しました。新しいシェルでpreflightは28件すべて成功しました。GPU推論は未実施です。

PR本文には、新HEADでの再実行結果と前回HEADから参照した証拠をそれぞれ記載しました。新HEADのCIはキューに入りました。[CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46234956428)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}