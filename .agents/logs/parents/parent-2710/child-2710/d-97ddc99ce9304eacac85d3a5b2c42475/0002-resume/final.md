B00の既存キャッシュ6,935枚を再利用し、新規描画0枚でA0を公開しました。学習2,048枚は18軌道で、QA 32枚・stress 32枚・fit用合成val 16枚はそれぞれ別軌道です。編集対象1,024 IDにA0のJPEGを差し替える試験では、全2,048件の画像バイト列と疎教師が一致しました。

[共通manifest](https://github.com/Motoki0705/tennis-lab/blob/b78fc49a4e5d56ab64cd320b1fbd7d4c248c037a/outputs/court_detection/campaign/weather-sun-ablation-v1/inputs/view-manifest.json) のSHA-256は `a253af5aff4927cc5dabdca095149e8bf7662e4d3136222637333ac89504494b` です。実画像 `real-video-v1` は元storeの全8 shardを検証しました。val/test間の動画重複は0件で、B00撮影491フレームと実画像8,840枚の照合でも近似一致は0件でした。会場名による照合は未実施です。[検証記録と層別案](https://github.com/Motoki0705/tennis-lab/blob/b78fc49a4e5d56ab64cd320b1fbd7d4c248c037a/knowledge/runs/run-court-weather-sun-foundation/README.md)

設定監査の指摘を修正し、HEAD `b78fc49a4e5d56ab64cd320b1fbd7d4c248c037a` でpre-commitが通過しました。push前検証を再実行中です。A0の100更新計測は共有queueに登録済みです。PR作成と速度・VRAM・U候補の報告は、それぞれの結果確認後に進めます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T170637Z_5afa22dcd0dd_court-weather-sun-prepush-fixed"]}}