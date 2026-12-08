GPU上で1,038個のGaussianを初期化し、完全Kによる投影の最大誤差が **0.00000102 px** であることを確認しました。15°の柱影は **3.903118 m** で、Gaussianの広がりと影mapの画素化を含む独立CPU計算と一致しました。旧fixtureは理想中心線の3.732051 mを基準にして停止したため、有限Gaussianの参照値と影の向き・薄板の遮蔽を検査するよう修正しました。 [GS-IR固定commit](https://github.com/Motoki0705/GS-IR/tree/9d8b51d6a771f8092fb2718a6137f8d5ab842202)

CPUテスト24件が通過しました。終了した2件のGPUキュー占有は累計約83秒です。修正版を再投入し、結果を [draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) に記録しました。ローカルHEAD `a0d691715f0c9123531d765a51a211b2693a40e5` のpushは、共有CPU枠待ちで打ち切ったpre-pushの再検証後です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203809791449043729_2026-12-02T05-43-28-550956270Z_3448398_i2710-gsir-fixture-shadow.job"]}}