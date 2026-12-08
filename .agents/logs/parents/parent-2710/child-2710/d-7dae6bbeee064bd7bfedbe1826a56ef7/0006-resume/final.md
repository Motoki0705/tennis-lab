固定幅整数型の修正後、WeatherEditのCUDA wheelをビルドできました。forkの `3fc81fb78de7528894e6fc508cdd8506afbcbf5e` から生成し、`cuobjdump` でnative `sm_120` のcubinを4件確認しました。CPU上で拡張のロードと `rasterize_weather` の公開も確認済みです。[WeatherEdit fork](https://github.com/Motoki0705/WeatherEdit/commit/3fc81fb78de7528894e6fc508cdd8506afbcbf5e)

規約テスト113件が成功し（pytest 21.02秒、全体24.76秒）、`757f9e603a40a445fc58c2aac3400744db3d5f36` をpushしました。CIの起動を確認し、wheelのハッシュと実行証拠を追記しました。[ドラフトPR #3194](https://github.com/Motoki0705/tennis-lab/pull/3194)

GPU smokeを共有queueの `all` 枠に登録しました。実行上限は14分、終了猶予は10秒です。既知平面の4視点、B00の70万粒の霧、16視点の候補を順に測るジョブで、GPU実測は完了待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203824293508843902_2026-12-02T01-41-46-491156097Z_2093930_i2710-w1-weatheredit-smoke.job"]}}