#3548 の実装を push し、`Closes #3548` 付きの ready PR を作成しました。 [PR #3553](https://github.com/Motoki0705/tennis-lab/pull/3553)

- ブランチ `codex/parent-3524-issue-3548-primary`、HEAD `e254436be610a680c8dc4628a2a49836646ae5f7`
- 対象3パッケージと専用テスト、CLI監査登録を削除しました。標準配置の共有テストを維持し、公開V6のLOCO読込テストを移設しました。
- 受入テスト775件、標準配置などの回帰テスト68件、prepush 297件、pre-commit が成功しました。knowledge の6リンクを固定し、`kg_validate.py` のエラー・警告は0件でした。

旧モジュールへの参照は削除済みモジュールの規約登録と過去記録に限られます。GitHub CI は起動済みです。結果確認は親のレビュー進行に引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}