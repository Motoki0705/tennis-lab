A0は1,200更新と実画像val 4,468枚の評価を完了しました。リサイズ後のKP平均は104.384 px、中央値は65.309 px。LINE Diceは0.36995、SEG mIoUは0.24474、semantic LINE mIoUは0.17411でした。

fitと実valのqueue占有は計0.894時間、GPUピークはそれぞれ11.655 GiBと2.985 GiBでした。初期重み、9,600 draw、最終checkpoint、実valの順序を照合しました。新旧checkpointではbackboneの重みハッシュが一致し、学習した後段には差がありました。 [実測記録](https://github.com/Motoki0705/tennis-lab/blob/6c6f6113a89fc02ecc02fb55a5632a1ec60cba4c/knowledge/nodes/court_detection/000088-run-court-weather-sun-a0-production-20261205.md)

PR本文は更新済みです。記録commit `6c6f6113a89fc02ecc02fb55a5632a1ec60cba4c` はpush前検証中です。残る4条件は共通プールへの公開待ちで、原画像座標のKP14・H成立率・実testは5条件の本比較に残っています。 [PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T005436Z_966f17122561_court-weather-sun-prepush-a0-production-results"]}}