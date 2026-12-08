B00の16更新時点では、4視点の受光点の中央値がコート面より1.36〜1.44 m上にあり、カメラ近傍に集中していました。固定32視錐台とSfMの地面点から共通の影map範囲を作り、その範囲に影を落とし得るGaussianを残すよう変更しました。

全429撮影画像でgeometryを2,000更新まで進め、16更新と2,000更新の両方で従来範囲と新範囲を比較するジョブを投入しました。上限は14分です。直射の回復、ネット影、定常速度は結果受領後に確認します。

CPUテストはtennis-lab側9件、fork側3件が成功しました。再現手順のローカルHEADは `66efaed9dad231f1aecbe468d1b7fd6e38808b13`、forkの公開済みHEADは `0a265ef341e47b842b63c5fb47c31d17729e2844` です。測定結果は既存の [draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) に追記します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203806967908256937_2026-12-02T06-30-32-091743062Z_4017942_i2710-gsir-b00-geometry-shadow.job"]}}