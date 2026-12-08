B00の固定撮影429視点で静的3DGS・2DGSが各100反復を完走しました。両方のPLYで217,407個のGaussianと有限値を確認しました。

| 診断 | GPUキュー占有 | GPU総使用量の最大サンプル |
| --- | ---: | ---: |
| B00 3DGS | 60.467秒 | 1.55 GiB |
| B00 2DGS | 46.030秒 | 1.40 GiB |
| 雨・霧MPM | 合計13.322秒 | 各2.49 GiB |

雨・霧のMPMはCUDA初期化後、Taichiの2 GiB予約プールを使い切り、tick 0の前に停止しました。同じ入力とseedで4 GiBの再試行を投入しました。診断用TSDFも投入し、深度打切りはB00のスケールで80 m相当としました。失敗を含む累計GPU占有は143.866秒（0.03996 GPU時間）です。Video-SDSの13 GiB内での成立と本番費用は未確定です。

測定値と成果物のSHA-256をrun READMEに記録しました。CPUテスト15件、ruff、シェル構文、ナレッジ検証が通過しました。ローカルHEAD `956b64daa511a8a3aaf4ddd7f9ca01e0bf02f1d6` のpre-push検証を起動済みです。公開HEADは `aa52e751bcb1f1a7831a3f733383447922fe8aff` で、診断結果はPR本文にも追記しました。 [Draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203809298461351762_2026-12-02T05-51-41-538648237Z_3519713_i2710-w2-mpm-rain-4gib.job","0-8203809298104388381_2026-12-02T05-51-41-895611618Z_3519759_i2710-w2-mpm-fog-4gib.job","0-8203809297769270961_2026-12-02T05-51-42-230729038Z_3519710_i2710-w2-b00-tsdf-100.job"]}}