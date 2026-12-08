B00の3,000更新checkpointから、geometry 30,000更新までの9段、64方向のvisibility bake、8光条件の直射v2計測を共有queueへ投入しました。初段が4,000更新まで進んだことを確認しました。直射の合否は末尾jobの終了後に判定します。

[draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) を更新しました。ブランチは `codex/parent-2710-issue-2710-r3dg`、HEADは `3213024975978337c7960539a1d5ff19a3ff4b03` です。CPUテスト14件（追加1件）、規約テスト113件、CIとKnowledge libraryが通過しました。直射計測用wheelはsm_120とSHA-256を照合済みです。[固定fork `d6d5c46f103a6e20f760afc10d484fb4109ded76`](https://github.com/Motoki0705/Relightable3DGaussian/commit/d6d5c46f103a6e20f760afc10d484fb4109ded76)

投入前の実測は累計0.2721 GPU時間で、3,000更新時点は1,048,354 Gaussian、GPU総使用量の観測ピークは4.23 GiBでした。残りの前回ローカル試算は20.2〜43.5 GPU時間です。meiji-iaは名前解決に失敗し、sm_80ビルドとA100 fixtureは未実施です。A100の所要見積もりには、VPN経由の接続回復と実測が必要です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203603918538149265_2026-12-04T14-54-41-461850734Z_4098571_i2710-r3dg-b00-tnt-direct-sun-v2.job"]}}