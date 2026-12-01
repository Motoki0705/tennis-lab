[PR #2997](https://github.com/Motoki0705/tennis-lab/pull/2997) を `main` 向けに ready で作成しました。`Closes #2961` を確認済みです。

`bcdc554749fd8dc5b23fe224559d5c8244157fac` を `git revert` し、取り消しコミット `ca56f6ccb0d036bd8bed5d3d6e31464dfc5b67ce` を push しました。このコミットが PR の HEAD です。対象の身体配置の実装・テスト2ファイルは、取り込んだ main `11afef22a1ed05f467c32ab0a79fc96c4f7bfeba` と一致しています。

- 取り消し前の検証ジョブは終了値0、全体で280.04秒でした。単体484件（19.68秒）、PostgreSQL結合41件（73.11秒）、パイプライン結合・境界検査82件（150.57秒）が成功し、`db check` で差分は検出されませんでした。
- 取り消し後は、身体配置の単体4件（4.69秒）、pre-commit（Ruff・mypy）、`git diff --check` が通りました。

[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46406025455) は確認時点で実行中です。main の既知の境界検査失敗は [専用PR #2993](https://github.com/Motoki0705/tennis-lab/pull/2993) で対応中で、そのマージ後に main を取り込む予定を PR 本文に記載しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}