[最終報告](https://github.com/Motoki0705/tennis-lab/blob/dd0ddc39e36057263cb6449673e37f7258e16f38/knowledge/research/meiji-player-gap-heading/report.md)、終了時の `state.md`、[group-i3277-meiji-player-gap-heading](https://github.com/Motoki0705/tennis-lab/blob/dd0ddc39e36057263cb6449673e37f7258e16f38/knowledge/nodes/tennis_scene/000191-group-i3277-meiji-player-gap-heading.md) を `codex/research-meiji-player-gap-heading` に push しました。完全 HEAD は `dd0ddc39e36057263cb6449673e37f7258e16f38` です。PR の本文と draft 状態を照合し、`Knowledge library` CI の起動を確認しました。 [PR #3424](https://github.com/Motoki0705/tennis-lab/pull/3424)

最終報告には、実験15件で停止した根拠、独立再現、最終testで消失が57→24区間に減ったこと、向きと副指標の非劣性、使用量と再開条件をまとめました。局所再配置による向きの上積みは、弱い参照と映像で確認された範囲です。`hypotheses.md` は H002・H003・H006・H013 を終了時点にそろえました。`summary.md` には取り込み結果が反映済みのため変更はありません。

E010 の「新たな135°以上はすべて反転区間」という記述には、E012 で反転区間外と判定した clip_012 P3 f784 が例外になります。既存の実験記録と ledger は保持し、最終報告に両方の根拠を記しました。

**PR #3424 の本文案**

````markdown
Closes #3308
Refs #3277

## 変更内容

明治 multiview-v6 の人物の短時間消失と向きの急変の研究を終了し、最終報告 `knowledge/research/meiji-player-gap-heading/report.md`、終了時点の `state.md` と仮説一覧、昇格済みの5 run をまとめる `group-i3277-meiji-player-gap-heading` を揃えました。

実験15件で予算に達して停止しました。事前登録した E014（G90F45）は最終test 11 clip で `eligible=true` となり、消失区間は57→24、向きと全副指標は非劣性でした。局所再配置による向きの上積みは弱い参照と映像で確認しました。評価の準備は #3317、取り込みは #3404、付随記録は #3309 にあります。

## 実行証拠

```json
{
  "head_sha": "dd0ddc39e36057263cb6449673e37f7258e16f38",
  "status": "passed",
  "command": ".venv/bin/python .agents/skills/knowledge-control/scripts/kg_validate.py --check-summary --base-ref origin/main && .venv/bin/python .agents/skills/knowledge-control/scripts/kg_repro_paths.py",
  "exit_code": 0,
  "result": "25.355秒。862ノードでエラー0・警告0。529 repro.sh・710スクリプト参照で欠落0・検証不能0。最終報告の7項目、主指標の転記、使用量の集計、group の5メンバーと報告へのリンク、事前登録のハッシュを照合した。"
}
```

## 検証範囲と残課題

変更は記録とノード連番です。pytest の追加は0件で、pre-commit は対象ファイルなしで終了しました。最終testの記述は保存済みの研究記録に基づきます。G90F45 を基準に次の研究を始めるには、公開 v6 の再生成か評価条件の再合意が必要です。
````

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}