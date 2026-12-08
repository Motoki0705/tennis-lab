A0の本番fitと依存付き実valを共有queueへ登録しました。1,200更新、warmup 120、seed 42、compile無効で、fit中のvalidationとcheckpoint保存は最終更新で各1回です。凍結済みの学習2,048視点と実val 4,468件をCPUで照合しました。A0の先行投入は、他条件の生成に依存しないことと共有GPUの空き時間を抑える目的をREADMEに記録しました。実testは5条件がそろった時点で評価します。[実行手順](https://github.com/Motoki0705/tennis-lab/blob/e99d92e8005d9f7356bedd0868f86fad0f3f7423/knowledge/runs/run-court-weather-sun-foundation/README.md)

W1/W2/S1/S2は、公開物がそろえば1コマンドでfitと実valを投入できます。variantのSHA-256、編集1,024 IDとJPEG、凍結32視点のno-edit QA合格を投入前と実行時に照合します。各条件の初期重みとdraw順もA0に照合します。CPUテストは13件成功（14.43秒）し、Ruffも通過しました。4条件の本番公開物との接続確認は未実施です。

ローカルHEADは `e99d92e8005d9f7356bedd0868f86fad0f3f7423` です。[PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188)への反映は、A0のfit・val結果、初期重みとdraw順のハッシュ、所要時間、ピークメモリを確認してから行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203603687626252735_2026-12-04T14-58-32-373747264Z_4189146_i2710-court-weather-sun-a0-val.job"]}}