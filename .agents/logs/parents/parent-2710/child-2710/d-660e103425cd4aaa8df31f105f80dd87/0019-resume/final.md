**S1の直射判定は不合格でした。** 30,000更新・天候箱ありで7/8条件の床面可視率中央値は1.0でした。方位0°・高度45°は中央値0.0で、可視率0.9以上の床点は7,000更新の32.9%から28.2%に減りました。支柱影の終端差は4条件とも0.12 m以内でした。[全8条件の測定と遮蔽成分の統計](https://github.com/Motoki0705/tennis-lab/blob/c3285c776ca3efb25af5d1f86193c753086be920/knowledge/runs/run-court-weather-sun-gsir/README.md)

遮蔽成分の中心中央値はX=9.57 m、高さ8.10 m、最大軸σは0.585 m、opacityは0.998でした。該当条件の固定カメラでは、CPUで抽出した遮蔽中心のうち93個が画面内に入り、手前の透過率が0.5以上と推定されたのは1個でした。直射基準の未達で、AO bake以降は未投入です。

geometry延長と直射計測の9件で2,293.00秒、S1累計は**1.425 GPU時間**です。遮蔽問題の解消後に必要な後段費用の参考値は0.61〜1.23 GPU時間です。

記録はローカルHEAD `c3285c776ca3efb25af5d1f86193c753086be920` にコミットしました。対象テスト32件とknowledge整合性検査は成功しました。規約テストの成功を確認してからpushし、[PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T133307Z_df1a4e4a6868_i2710-gsir-production-evidence-prepush"]}}