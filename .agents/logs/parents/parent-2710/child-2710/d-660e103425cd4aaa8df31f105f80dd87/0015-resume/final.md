WeatherEditと一致する天候箱をS1に接続しました。箱内に中心があるGaussianだけを直射の遮蔽に使うため、箱外の建物の影は再現対象外です。2,000更新から4,500・7,000更新へ再開する2件を投入しました。高度45°・75°の固定8視点で、各checkpointの箱あり・なしを比較します。

定常計測から、残りの本番費用は**1.34〜2.40 GPU時間**と見積もりました。計測後半の中央値は1.55 GPU時間で、既消費は985.46秒です。材質は中央値0.202秒/更新、影map再利用時の編集描画は0.230秒/視点でした。

CPUテストはtennis-lab側10件、fork側5件が成功しました。ローカルHEADは `17214cb457f82ee04047005e82a492b2c70ed264`、公開済みのfork HEADは `b5f4034a8eb8b8a7ee30d02e73c600d4c5fffc1a` です。可視率と影の測定結果を受領後、[draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) に反映します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203803937335335815_2026-12-02T07-21-02-664664184Z_283818_i2710-gsir-caster-box-first.job","0-8203803936882014241_2026-12-02T07-21-03-117985758Z_283918_i2710-gsir-caster-box-second.job"]}}