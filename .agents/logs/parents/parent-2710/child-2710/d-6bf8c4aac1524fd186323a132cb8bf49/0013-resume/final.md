W2の本番準備はGPUメモリ判定で停止しました。雨の **9フレーム・720×480** の初回更新で、VAEの `conv3d` が **20.02 GiBの追加確保**を要求し、CUDA OOMになりました。GPU総使用量の最大サンプルは8.80 GiB、Torchの最大確保／予約は6.72／8.50 GiBでした。完了更新は0件で、秒／更新と霧の本番形状は未計測です。

- 小型SDSは雨・霧ともに3更新を完了し、有限のloss、非ゼロ勾配、重みの更新を確認しました。warm更新は4.07〜4.49秒、GPU総使用量は最大10.22 GiBでした。本番放出数のMPMも両方259 tickを完了しました。
- 共通天候箱のTSDFは429視点、voxel幅0.005 NHT単位、深度上限46.4 mで9,218 blockを融合しました。ピークRSSは5.26 GiBです。メッシュのSHA-256は `3f85120cf6d6486d1670ad9f2b55483f543869f599d6737680ebf1c342240b64` です。 [メッシュ](https://github.com/Motoki0705/tennis-lab/blob/0842c95d8776cb37704e9c3a8a7d1867b9165029/outputs/court_detection/campaign/weather-sun-ablation-v1/w2-smoke-results/b00-tsdf-common/fuse_post.ply)
- 校正32視点のメッシュ命中率は床66.6%、支柱候補54.8%、フェンス候補30.0%でした。ネットROIは面付近7.6%、面より奥69.2%、非命中20.9%で、網の面の欠損が目立ちました。 [視点別QA](https://github.com/Motoki0705/tennis-lab/blob/0842c95d8776cb37704e9c3a8a7d1867b9165029/knowledge/runs/run-court-weather-sun-letitsnow/mesh-qa-evidence.json)
- 失敗・取消を含む29件で **0.42457 GPU時間**を消費しました。静的3DGS・2DGS、TSDF、MPMの残費用は **p10／p50／p90で1.759／2.126／3.257 GPU時間**です。p50は消費分込みで2.550時間となり、W2配分の2.5時間を超えます。フルSDS、キャプチャキャッシュ、rollout、描画を含む総費用は算出できません。 [費用の根拠](https://github.com/Motoki0705/tennis-lab/blob/0842c95d8776cb37704e9c3a8a7d1867b9165029/knowledge/runs/run-court-weather-sun-letitsnow/cost-evidence.json)

Draft PR #3233へpushし、実行証拠を更新しました。branchは `codex/parent-2710-issue-2710-w2`、公開HEADは `0842c95d8776cb37704e9c3a8a7d1867b9165029` です。CPUテスト24件、規約テスト113件が通過し、CIは起動済みです。 [PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46891087874)

固定forkは [Let it Snow! `dc8a036bd11227944ae030ac4c531cefae6e1c5b`](https://github.com/Motoki0705/let-it-snow/commit/dc8a036bd11227944ae030ac4c531cefae6e1c5b) と [2DGS `4fa2e12c1a3c8ea7443a4eb2478db2e495ac7438`](https://github.com/Motoki0705/2d-gaussian-splatting/commit/4fa2e12c1a3c8ea7443a4eb2478db2e495ac7438) です。

親には共有メッシュの採否と、W2を再開する場合のメモリ対策・GPU配分の判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}