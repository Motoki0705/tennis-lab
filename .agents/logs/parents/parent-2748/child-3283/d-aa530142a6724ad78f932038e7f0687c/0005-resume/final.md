E 対照で勝者の確定が減った原因は **(b) 入力の性質** と判定しました。B だけが確定したのは観測境界で19点、既知境界で18点です。両境界とも14点で、B がネットミスの裏づけに使った後続バウンドが E の入力になく、うち13点ではポイント終了後の接触として注釈から除外されていました。B の接触列を E の入口で再生すると、該当する全点で B のルール出力と一致しました。 [点別照合](https://github.com/Motoki0705/tennis-lab/blob/c6099a06a25f67f6024b1409dab8b181e666e283/knowledge/runs/run-meiji-v6-error-propagation-pilot/control-point-audit.csv)

[人向けの確認表](https://github.com/Motoki0705/tennis-lab/blob/c6099a06a25f67f6024b1409dab8b181e666e283/knowledge/runs/run-meiji-v6-error-propagation-pilot/decision-material.md)を同じ集計スクリプトから生成しました。32指標の値・分母・算出可能率と、種類ごとの合意前の案を載せ、合意欄3つは空欄です。

事前登録後の追加採点は train・val 58本の保存済み68スコープが対象です。観測境界の対照では、勝者の誤確定は B が0/31、E が1/18でした。全34条件の延べ集計は以下のとおりです。 [条件別の誤確定 CSV](https://github.com/Motoki0705/tennis-lab/blob/c6099a06a25f67f6024b1409dab8b181e666e283/knowledge/runs/run-meiji-v6-error-propagation-pilot/misconfirmation.csv)

| 境界 | 勝者の誤確定 / 採点 | 終了原因の誤確定 / 採点 |
| --- | ---: | ---: |
| 観測 | 11/342（3.22%） | 26/299（8.70%） |
| 既知 | 3/327（0.92%） | 11/284（3.87%） |

ローカル HEAD は `c6099a06a25f67f6024b1409dab8b181e666e283` です。最新取得の `main` を取り込み、knowledge 854ノードでエラー・警告0件、既存テスト3件通過、事前登録 `e7bfdf0850b6a638ba409aecb0efd7050091ce6c` の条件ファイルと既存CSV 2件のバイト一致を確認しました。規約テストをローカルジョブに投入しました。結果確認後に [PR #3371](https://github.com/Motoki0705/tennis-lab/pull/3371) へ push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T051237Z_bc16c68fa800_c17-followup-prepush"]}}