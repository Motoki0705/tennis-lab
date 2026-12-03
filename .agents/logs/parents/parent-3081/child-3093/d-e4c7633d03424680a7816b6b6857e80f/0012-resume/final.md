GPU 投入の既定を1スロットにする修正と、Python 3.6 で LSF の標準出力を回収する修正を、実機で確認したコミットを含む既存 PR に統合しました。base は `main`、本文は `Closes #3093`、HEAD は `bd58fd35878fce377a42b53f763b81f4037515a1` です。[実装 PR #3232](https://github.com/Motoki0705/tennis-lab/pull/3232)

- 対象テスト30件成功（33.55秒）、pre-commit の ruff・mypy 成功、push 前の規約テスト127件成功（67.21秒）。統合 HEAD の検証はローカルで行い、push 後の CI 起動を確認しました。
- #3230 は本文に統合先を記載して閉じました。[旧 PR #3230](https://github.com/Motoki0705/tennis-lab/pull/3230)
- #3258 の本文を `Refs #3093, #3232` に更新しました。更新後に確認した HEAD は `c3565acd06a83e5c0c0bc4fc659dd76eb50d3698` です。[記録 PR #3258](https://github.com/Motoki0705/tennis-lab/pull/3258)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}