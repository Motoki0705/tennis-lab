Round 2の独立監査110件を裁定し、旧版との比較を[レビュー記録](https://github.com/Motoki0705/tennis-lab/blob/1262d88cadce9288f510538f34ae5132a418f269/knowledge/nodes/event_vlm/000007-run-i3149-domain-corpus-review.md#L318)にまとめました。

| 指標 | 旧版 | 改修版 |
| --- | ---: | ---: |
| 固定標本の正確性 | 6／48 | 5／48 |
| Nの知識ID／本文token | 35／19,536 | 10／6,910 |
| Mの知識ID／本文token | 40／24,025 | 29／10,835 |
| 出典数の下限に達した必須セル（N／M） | 19／34・19／34 | 14／34・19／34 |
| 確認した重大欠陥 | 9件 | 4件 |

合成29親系列・76例を全数確認し、全ゲート通過は70／76例、必要条件・例外の完全保持は57／76例でした。旧版の重大欠陥は2件の修正を確認し、7件は該当主張または欠陥部分が消えました。改修版では、選外図版への依存、研究の集計範囲の拡張、ポイント外試技へのV4正例リンク、遮蔽時の一律保留を確認しました。review → fix → re-reviewは達成し、ゲート違反ゼロ・重大欠陥ゼロ・必須セル充足は未達です。

[改修版の6 manifest](https://github.com/Motoki0705/tennis-lab/blob/1262d88cadce9288f510538f34ae5132a418f269/knowledge/runs/run-i3149-domain-corpus-review/revision-manifest-pins.json)はすべて一致しました。標本seedは `314903`、SHA-256は `42ce65732c852d2f5e0d5730c8e9279c54329cd52b83757e1cff1b3d4b316d2b` です。独立票のゲート別一致は、権利・来歴110、評価隔離110、競技・版107、出典支持106、個人情報109で、各110件です。評価隔離の独立票は両名とも未確認で、裁定時に固定評価資産と個別照合しました。

判定役は入力7,999,316、cache除外入力1,376,724、出力517,609 tokenで上限内でした。統合担当の準備ターンは別計上で入力66,493,357、cache除外入力1,212,077、出力254,150 tokenです。今回の裁定ターンの実測は終了レシートに残ります。

`codex/parent-2750-issue-3149-primary` の最終HEADは `1262d88cadce9288f510538f34ae5132a418f269` です。pre-commit、関連pytest 93件、knowledge検証が通過し、比較レポートのSHA-256も再生成して一致しました。最終HEADのpush前規約テストを起動済みです。結果の受領後に[draft PR #3256](https://github.com/Motoki0705/tennis-lab/pull/3256)を更新します。

実行レシートの照会時に、認証情報の形式に見える非公開値がツール出力に表示されました。その後の照会は使用量フィールドに限定しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T215321Z_cdf6d69c80da_corpus-review-round2-final-prepush"]}}