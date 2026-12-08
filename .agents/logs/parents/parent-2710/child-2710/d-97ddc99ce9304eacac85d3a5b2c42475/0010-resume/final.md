A0は1,200更新とcheckpoint保存まで完了しました。最終validation中にjob全体のホストメモリ使用量が8.16 GiBに達し、8 GiBの運用上限でfitが停止しました。GPU全体のピークは11.65 GiB、fitのqueue占有は31分09秒でした。後続の実valはfit失敗を検出し、採点前に終了しました。

[保存済みcheckpoint](https://github.com/Motoki0705/tennis-lab/blob/2a1078b637f8bd0a34b0d2e967a6f1a60fe246d1/outputs/court_detection/campaign/weather-sun-ablation-v1/runs/A0-s42/logs/version_0/checkpoints/update-00001200.ckpt) をCPUで読み込み、`global_step` と246件のoptimizer stateがすべて1,200であることを確認しました。初期重みとdraw順の実測ハッシュは欠測です。中断の証拠をREADMEとknowledgeに記録し、knowledge検証はエラー・警告0件、再現パスのテストは14件成功でした。ローカルHEADは `2a1078b637f8bd0a34b0d2e967a6f1a60fe246d1` で、[PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188)へのpushは未実施です。[実行記録](https://github.com/Motoki0705/tennis-lab/blob/2a1078b637f8bd0a34b0d2e967a6f1a60fe246d1/knowledge/nodes/court_detection/000086-run-court-weather-sun-a0-fit-20261205.md)

親には、保存済みcheckpointから同じ資源上限で独立したvalを先に回収するか、5条件比較に必要な実測ハッシュをcheckpoint保存時に記録する形でA0を再実行するか、判断をお願いします。実testは5条件がそろった時点で評価します。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}