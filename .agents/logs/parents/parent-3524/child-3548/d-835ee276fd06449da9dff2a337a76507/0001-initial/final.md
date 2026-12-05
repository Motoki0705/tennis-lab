#3548 の削除を `codex/parent-3524-issue-3548-primary` の `e254436be610a680c8dc4628a2a49836646ae5f7` にコミットしました。3パッケージと専用テストを削除し、標準配置の共有テストを維持しました。公開V6のLOCO読込テストは読込側のテストへ移しました。

標準配置・motion alignment・LOCO読込の68件、規約テスト選択器の15件、pre-commit が成功しました。knowledge の6リンクを固定し、`kg_validate.py` はエラー・警告ともに0件でした。旧モジュール名の一致は、削除済みモジュールの規約登録と過去記録に限られます。 [#3548 の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3548#issuecomment-7434005529)

PostgreSQL 17 を使う analytics・多視点・FastHMR/GVHMR の受入テストと prepush を起動しました。両ジョブの成功確認後に push し、`Closes #3548` を付けた ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T071246Z_0e30c61de35a_i3548-acceptance","20261205T071246Z_4e26e0234082_prepush"]}}