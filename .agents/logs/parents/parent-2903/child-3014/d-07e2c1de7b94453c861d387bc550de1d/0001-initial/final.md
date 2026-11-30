#3014 を実装して push し、`Closes #3014` を含む ready PR を作成しました。 [PR #3016](https://github.com/Motoki0705/tennis-lab/pull/3016)

- ブランチ `codex/parent-2903-issue-3014-primary`
- 完全な HEAD `c2d86b20b270c477d2f8a3f3aa7572a9078f0231`

Skill に、`## 実行証拠` は `json` ブロック1つだけで構成し、補足は別の `##` 見出しに置くと明記しました。`merge-knowledge` は、節の欠落、JSON ブロックの欠落、ブロック外の内容に応じた診断を返します。

単体・文書テスト151件（追加7件）、CLI 回帰テスト12件、pre-commit の ruff・mypy が通過しました。本文602例で変更前後の受理・拒否が一致しました。CLI テストは `tl-registry` の不足を解消するため、同じ Rust ソースツリーの検証済みバイナリを作業ツリーに配置して再実行しました。

PR CI は実行中です。CI の結果と、マージ後に実ホストで `runtime.skill_notice` が届くことの確認を親に引き継ぎます。 [PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46448654662)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}