Round 2の独立監査と版比較を公開し、[draft PR #3256](https://github.com/Motoki0705/tennis-lab/pull/3256)を更新しました。ブランチは `codex/parent-2750-issue-3149-primary`、HEADは `1262d88cadce9288f510538f34ae5132a418f269` です。

**review → fix → re-reviewは達成しました。必須ゲートの違反ゼロ、重大欠陥ゼロ、必須セル充足は未達です。** 旧版の重大欠陥9件のうち、2件は修正を確認し、7件は該当主張または欠陥部分が消えました。改修版では、選外図版への依存、研究の集計範囲の拡張、ポイント外試技へのV4正例リンク、接点遮蔽時の一律保留の4件を確認しました。

| 同じrubric v2での比較 | 旧版 | 改修版 |
| --- | ---: | ---: |
| 固定標本の正確性（全体[local path]） | 6／48・2／23・6／46 | 5／48・2／23・5／46 |
| Nの知識ID／Qwen本文token（1,000 token当たり） | 35／19,536（1.792） | 10／6,910（1.447） |
| Mの知識ID／Qwen本文token（1,000 token当たり） | 40／24,025（1.665） | 29／10,835（2.677） |
| 出典数の下限に達した必須セル（N／M） | 19／34・19／34 | 14／34・19／34 |
| 繰り返しの知識IDリンク（N／M） | 25／60・59／99 | 5／15・15／44 |
| 採用合成標本の教育的構成2点 | 15／26 | 8／8 |

合成は29／29親系列、76／76例を監査し、全ゲート通過は70／76例、必要条件・例外の完全保持は57／76例でした。独立票の一致は、権利・来歴110、評価隔離110、競技・版107、出典支持106、個人情報109で、各110件です。評価隔離は両名とも未確認とし、裁定時の固定評価資産との個別照合で該当0件を確認しました。自然文の独立監査は45行中16行です。pilot CPTと下流効果は未検証です。 [監査と裁定の記録](https://github.com/Motoki0705/tennis-lab/blob/1262d88cadce9288f510538f34ae5132a418f269/knowledge/nodes/event_vlm/000007-run-i3149-domain-corpus-review.md#独立判定と裁定)

改修版 `curated-3149-r1` の6 manifestはすべて固定値と一致しました。抽出seedは `314903`、標本SHA-256は `42ce65732c852d2f5e0d5730c8e9279c54329cd52b83757e1cff1b3d4b316d2b`、rubric v2本文SHA-256は `745503add47de3a313afa3823ea077e48a6b398a68fe9be2ef05ca43afa9044b` です。 [6 manifestの完全なSHA-256](https://github.com/Motoki0705/tennis-lab/blob/1262d88cadce9288f510538f34ae5132a418f269/knowledge/runs/run-i3149-domain-corpus-review/revision-manifest-pins.json)

pre-commit、関連pytest 93件、knowledge検証849ノード、push前規約pytest 223件（212.51秒）が通過しました。PR上で `CI` と `Knowledge library` の起動を確認しました。判定役の使用量は入力7,999,316、cache除外入力1,376,724、出力517,609 tokenで上限内です。統合担当の準備・裁定は別計上で入力146,134,049、cache除外入力2,747,553、出力569,839 tokenでした。

親には、研究範囲とV4ラベルの照合、図表の来歴と保留条件の検査、必要条件を保持する再抽出の3案の採否と、最終版の判断を返します。前ターンのレシート照会では認証情報の形式に見える非公開値がツール出力に表示されました。今回の照会は使用量の数値に限定しました。 [次の改修案](https://github.com/Motoki0705/tennis-lab/blob/1262d88cadce9288f510538f34ae5132a418f269/knowledge/nodes/event_vlm/000007-run-i3149-domain-corpus-review.md#次の改修案)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}