B00の直射診断を2件、共有GPU queueに投入しました。従来の床点計測では偽の遮蔽が95.38〜97.65%でした。今回は同じ床ROIと8光条件で、Gaussian中心から求めた可視率を固定カメラと真上視点に描画して比較します。後続ジョブは、偽の遮蔽が5%を超え、床近傍が主因の場合にだけ始点オフセットを探索します。両ジョブとも待機中です。

- meiji-iaのLSF CPUジョブ3554は503秒で完了しました。3つのCUDA拡張でsm_80とwheelのSHA-256を照合しました。確定済みのGPU消費は手元0.8190時間、A100は0時間です。
- B00の既存smokeはgeometry 6更新・材質4更新・固定4視点で完了済みです。残りの材質学習とキャッシュ再利用時の1,024枚描画は、ローカル換算で4.33〜4.92 GPU時間です。A100の実行時間と正式QAの費用は未計測です。
- CPU回帰32件とpush前の規約テスト113件が成功しました。枝 `codex/parent-2710-issue-2710-r3dg` のHEAD `ccc48466d81185e497a8a09ac0ba1bc2026a832f` をpushし、CI起動を確認しました。 [draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) · [直射診断の固定fork `d6d5c46f103a6e20f760afc10d484fb4109ded76`](https://github.com/Motoki0705/Relightable3DGaussian/commit/d6d5c46f103a6e20f760afc10d484fb4109ded76)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203600558227334250_2026-12-04T15-50-41-772665749Z_1057325_i2710-r3dg-receiver-sun-offsets.job"]}}