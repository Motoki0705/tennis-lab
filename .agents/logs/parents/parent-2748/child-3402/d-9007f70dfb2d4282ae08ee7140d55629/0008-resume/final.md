開発90条件・180スコープの集計を確認し、確認用の48条件を凍結しました。E2は全水準が通過したため20%・30%を選びました。ほかの6軸は最弱水準から未達だったため、事前登録どおり弱い側の2水準を選びました。

| 軸 | 確認水準 |
|---|---|
| B1 | 1・2 px |
| B2・B5 | 0.1%・0.25% |
| B4 | 0.01・0.025 m |
| E1 | 1%・2% |
| E2 | 20%・30% |
| E4 | ±1・±2フレーム |

記録branchの `8fb982627032dc1f5856938b9ca01eed2e1a3df2` をpushし、リモートのHEADを照合してから全69本の再生を投入しました。再現スクリプトのパス指定を修正した後、push前の規約テスト188件と対象テスト8件が通過しました。凍結ファイルのSHA-256は `1ce0057a00b34e6512d144d06dec2f8051c874feb0c86b32a9c9ced1b1a5255f` です。[freeze.json](https://github.com/Motoki0705/tennis-lab/blob/8fb982627032dc1f5856938b9ca01eed2e1a3df2/knowledge/runs/run-meiji-v6-error-propagation/freeze.json)

再生と採点を含む保守的な見積もりは約2時間41分、専用DB約2.93 GiBです。全48条件・96スコープの保存を確認した後、test 11本を一度だけ採点します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T121526Z_e53b1a4c3d88_c22-confirmation-replay"]}}