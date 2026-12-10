B00の `court-000` を教師対象に、学習2,048視点、生成・校正QA 32視点、合成stress 32視点、fit用合成val 16視点を軌道単位で固定する実装をコミットしました。既存のNHT描画キャッシュを再利用し、W1/W2/S1/S2では共通の1,024学習IDのJPEGだけを差し替えます。[再現手順](https://github.com/Motoki0705/tennis-lab/blob/24e13f28aeefbe36ad051e04733703a2958714c2/knowledge/runs/run-court-weather-sun-foundation/README.md)

CPUジョブでは、B00の描画キャッシュ、撮影491フレーム、実画像 `real-video-v1` の元store・registryの照合まで通過しました。A0の学習入口と同一JPEGでの差し替えを検証中です。元動画の混入照合結果と凍結SHA-256は公開receiptで回収します。

ブランチ `codex/parent-2710-issue-2710-primary`、HEAD `24e13f28aeefbe36ad051e04733703a2958714c2`。pre-commitのruff・mypyと、教師保持・checkpoint評価を確かめるCPUテスト2件が通過しました。A0公開の成功を確認後、100更新のGPU速度計測を共有queueへ登録します。PRはpush前検証の結果を確認して作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T165336Z_c625ef9147d6_court-weather-sun-inputs","20261201T170115Z_6bcfab60cc75_court-weather-sun-prepush"]}}