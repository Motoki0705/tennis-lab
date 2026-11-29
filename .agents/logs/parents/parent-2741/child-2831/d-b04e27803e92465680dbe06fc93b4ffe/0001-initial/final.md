#2831 の成果PRを ready で作成し、`Closes #2831` を確認しました。ブランチは `codex/parent-2741-issue-2831-primary`、HEAD は `48a841dbdc570152eb17e5dcfb2d46a1c9e30205` です。main との競合はなく、差分は #2828 と同一です。 [PR #2837](https://github.com/Motoki0705/tennis-lab/pull/2837)

- **検証**　4foldの入力隔離、固定分母、参照の層別、イベント窓、幾何の来歴を検証する10件が14.09秒で通過しました。55件は保存alignmentが人物由来で、再利用判定には球由来の共有向きが使われていました。残る14件はその共有向きで校正を補っていました。新しい球非依存の共通幾何で69/69件が適格となったことと、警告対象の `clip_002`、`003`、`006`、`008`、`012` を保存済みmanifestで照合しました。 [検証記録](https://github.com/Motoki0705/tennis-lab/pull/2837#issuecomment-7250686000)
- **統合**　#2826 の後継 #2835 とは、どちらのマージ順でも `git merge-tree` が同じ統合結果を返しました。#2835 が先でもLOCOは独自の入力型と選手由来の幾何を使い、#2837 が先でも #2835 の `BallPointsV4` と v4/v5 の読み分けをそのまま適用できます。統合後の回帰テストは未実施です。 [PR #2835](https://github.com/Motoki0705/tennis-lab/pull/2835)
- **CIの残件**　同じHEADの旧CIでは構成監査が2件失敗しました。`loco_geometry:main` に実行前のパス検証と台帳登録が必要です。ローカル再実行は短時間枠を超えたため停止しました。新CIの起動を確認し、結果の確認は親のレビュー進行に引き継ぎます。 [旧CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46223156794) · [新CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46224848820)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}