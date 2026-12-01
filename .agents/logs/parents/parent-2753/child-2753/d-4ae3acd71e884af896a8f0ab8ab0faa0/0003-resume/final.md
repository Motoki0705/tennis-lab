[PR #2827](https://github.com/Motoki0705/tennis-lab/pull/2827) のCI失敗は、ポイント終了推定CLIが実行境界の台帳に未登録だったことが原因です。`inventory.py` にCLIと既存の `NonHydraPathBoundary.validate` の対応を登録し、pre-commitのruffとmypyを通過しました。

#2756 Phase 1〜4を含むmainをマージしました。`event_detection` の移動はmainから取り込み、PR側のimportはすでに有効だったため変更不要でした。Alembicのheadは `0003` の1本です。ローカルHEADは `56a3d9adb69fbfa3884d50e6372c689834f1a348` です。

規則v2のtrain/val 58点を両モードで前後比較し、各点の判定・保留理由、P0/P1/P2のスコア列と全指標が一致しました。自動イベント・追跡カバレッジ・3D入力のハッシュも全点で一致しました。`input_sha256` の差は、出典に含まれるHEADの更新だけで再現できました。test splitと終了原因GTは使用していません。

構成・analytics・PostgreSQL結合のテストは614件を収集し、実行中です。結果を確認してから同じPRへpushし、本文を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T082222Z_004d80b0d2a3_point-outcome-main-integration"]}}