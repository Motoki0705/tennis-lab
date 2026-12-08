Draft PR #3233を `aa52e751bcb1f1a7831a3f733383447922fe8aff` に更新しました。CPUテスト15件、規約テスト113件が通過し、PRのCIも起動しました。W2と2DGSの計4 CUDA wheelでネイティブ `sm_120` を確認し、依存ロックとwheelのSHA-256を記録しました。 [draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233)

初回の雨・霧MPMは、queue環境で `nvidia-smi` が見つからず、Taichi起動前に停止しました。WSLの配置を解決する修正と回帰テストを追加しました。初回2件のqueue占有は合計 **1.72秒（0.00048 GPU時間）** です。別途、Taichi CPUでは雨の16 tick連続実行と8＋8 tick再開で粒子IDが一致し、最大位置差は `3.28e-7` NHT scene単位でした。

修正後の静的3DGS・2DGSと雨・霧MPMの4件を共有GPU queueに登録しました。GPU上のSDS、13 GiB以内での成立、本番費用の実測は次段階です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203811921206505571_2026-12-02T05-07-58-793494428Z_2975255_i2710-w2-static-3dgs-fixture-v1.job","0-8203811920784259870_2026-12-02T05-07-59-215740129Z_2975349_i2710-w2-static-2dgs-fixture-v1.job","0-8203811920396190974_2026-12-02T05-07-59-603809025Z_2975468_i2710-w2-mpm-rain-fixture-v2.job","0-8203811919996322493_2026-12-02T05-08-00-003677506Z_2975553_i2710-w2-mpm-fog-fixture-v2.job"]}}