E001 を完了し、`5999c528758680bcfeda0f5f4f4895af873103cd` を実験ブランチに push しました。リモート HEAD を照合済みです。 [実験ブランチ](https://github.com/Motoki0705/tennis-lab/tree/codex/parent-3491-issue-3495-e001)

| train の項目 | 終端なし DP → 上限 | 終端あり DP → 上限 |
| --- | ---: | ---: |
| 得点後スコア | 28 → 30 | 30 → 32 |
| 勝者 A/B | 34 → 34 | 34 → 34 |
| 終了原因 | 25 → 25 | 25 → 25 |

最小棄却は両モードとも1件。得点後スコアの差は `clip_041` と `clip_042` で、現行 DP の経路を1クリップ1得点に絞ると両点とも一意になりました。費用で絞らない全合法世界では、上表の3項目はいずれも一意0点でした。指定した保留関門やサーブ面・端の観測を外しても、厳密な上限の件数は同じでした。 [表1〜3と感度分析](https://github.com/Motoki0705/tennis-lab/blob/5999c528758680bcfeda0f5f4f4895af873103cd/outputs/e001-candidates/E001-tables.md)

`clip_041` では、2本目のサーブ `e011`（552フレーム）に結び付いた返球 `e013`（641フレーム）の証拠を棄却すると、参照 v2 のダブルフォルトを再生できます。最小棄却で絞るとこの試行は `in` になるため、サーブ試行の一意性の増加には参照との不一致が含まれます。 [点別照合](https://github.com/Motoki0705/tennis-lab/blob/5999c528758680bcfeda0f5f4f4895af873103cd/outputs/e001-candidates/dp-discrepancies-train.json)

全28条件の train 採点が baseline と一致し、独立再生は全69点で得点台帳と一致しました。pytest 10件、Ruff、mypy、pre-commit が成功しました。再計測の条件別最大は37.551秒、690,956 KiB。対象 HEAD の CI は起動済みです。 [実行記録](https://github.com/Motoki0705/tennis-lab/blob/5999c528758680bcfeda0f5f4f4895af873103cd/outputs/e001-candidates/E001-evidence.md) · [出力 SHA-256](https://github.com/Motoki0705/tennis-lab/blob/5999c528758680bcfeda0f5f4f4895af873103cd/outputs/e001-candidates/sha256.txt) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47457162486)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}