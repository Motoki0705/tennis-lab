W1の固定カメラ描画とB00への合成を実装しました。[WeatherEditの公開fork](https://github.com/Motoki0705/WeatherEdit/commit/a1305796a93e06fa31514845c0169fa49dafd3d3) の `tennis-lab-i2710` に、固定commit `a1305796a93e06fa31514845c0169fa49dafd3d3` をpush済みです。

- tennis-labのローカルHEADは `204811e03e0f0011caf7907021f9fe7889a5482f` です。[ドラフトPR #3194](https://github.com/Motoki0705/tennis-lab/pull/3194) にW1の節を追記しました。ブランチのpushは規約テストの完了待ちです。
- CPUテストは追加10件を含む29件が成功しました（7.11秒）。pre-commitと、runディレクトリを対象にしたruff・mypyも成功しました。
- B00の32視点で交点88件を採用済みです。交点0件の3視点は色・有限性の評価に使い、幾何変位は欠測として扱います。A0の29点を長辺512換算で2 pxずらした試験では、現行の8 px探索窓で25点が欠測し、期待位置から1 native px以内に収まった点は0件でした。4方式共通の幾何QA判定に反映が必要です。

独立uv環境と規約テストは共有CPU・メモリの割当待ちです。GPU消費は **0 / 0.5 GPU時間** で、1,024枚の費用は未推定です。環境準備後にsm_120向けwheelを検証し、共有queueで既知平面、70万粒の霧、16視点の候補を順に測ります。正式QAには検証済みの遮蔽proxyが必要で、弱／中はW2との校正待ちです。[W1のREADME](https://github.com/Motoki0705/tennis-lab/blob/204811e03e0f0011caf7907021f9fe7889a5482f/knowledge/runs/run-court-weather-sun-weatheredit/README.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T005142Z_2e1ff88154bb_i2710-w1-venv","20261202T011620Z_9577c05bc98b_i2710-w1-prepush"]}}