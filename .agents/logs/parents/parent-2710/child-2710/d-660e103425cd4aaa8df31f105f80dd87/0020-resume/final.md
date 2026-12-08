**S1の直射判定は不合格です。** 30,000更新・天候箱ありでは8条件中7条件で床面可視率の中央値が1.0でした。方位0°・高度45°は中央値0.0で、可視率0.9以上の床点は7,000更新時の32.9%から28.2%に減りました。支柱影の終端は4条件とも理論長との差が0.12 m以内でした。[全8条件と遮蔽成分の測定](https://github.com/Motoki0705/tennis-lab/blob/c3285c776ca3efb25af5d1f86193c753086be920/knowledge/runs/run-court-weather-sun-gsir/README.md#30000更新での直射再判定)

学習と直射計測の9件で2,293.00秒、S1累計は**1.425 GPU時間**です。AO bake、材質分解、32視点QA、1,024枚生成は未投入です。遮蔽を解消した場合の後段費用の参考値は0.61〜1.23 GPU時間です。S1を続行するには、遮蔽対象の規則を見直して再検証するかの親判断が必要です。

draft PR #3193 に `c3285c776ca3efb25af5d1f86193c753086be920` をpushし、測定結果と実行証拠を追記しました。対象テスト32件と規約テスト113件が成功し、knowledge整合性検査はエラー・警告0件でした。CIとKnowledge libraryは起動済みです。ラベル付与ワークフローは起動エラーでした。[PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) · [固定GS-IR fork](https://github.com/Motoki0705/GS-IR/tree/9e27b70b50e4b49b58b787ba2cbbad78f0fe102a) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47345114476) · [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/47345114508)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}