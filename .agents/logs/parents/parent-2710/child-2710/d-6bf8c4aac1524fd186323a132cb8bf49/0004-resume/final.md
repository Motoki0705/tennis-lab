静的3DGSと2DGSのGPU順伝播・逆伝播が通過しました。4 Gaussianのfixtureで、GPU全体のサンプルピークは3DGSが **435.0 MiB**、2DGSが **274.3 MiB** でした。3DGSの遮蔽検証では、手前のopacity勾配が有限差分と一致し、背面粒子の勾配は0でした。失敗試行を含む累計queue占有は **24.05秒（0.00668 GPU時間）** です。

MPMの再試行は、Taichiが `libcuda.so` をロードできずtick 0の前に停止しました。WSLのドライバー配置をMPMプロセスに指定し、同じ入力で雨・霧を再投入しました。B00の静的3DGS・2DGSも各100 iterationの診断を登録しました。 [Taichiのドライバーローダー](https://github.com/taichi-dev/taichi/blob/v1.7.4/taichi/rhi/cuda/cuda_driver.cpp#L108)

記録と修正を含むローカルHEADは `28456c1ea0922c88173ff2f2beeaeab2eb1c2e21` です。CPUテスト15件とナレッジ検証は通過済みで、このHEADの規約テストは資源待ちです。SDSのGPU動作と13 GiB以内での成立は未確定です。 [draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203809924496433931_2026-12-02T05-41-15-503566068Z_3415822_i2710-w2-mpm-rain-v3.job","0-8203809924117494487_2026-12-02T05-41-15-882505512Z_3415872_i2710-w2-mpm-fog-v3.job","0-8203809923754167353_2026-12-02T05-41-16-245832646Z_3415997_i2710-w2-b00-3dgs-100-v1.job","0-8203809923405074828_2026-12-02T05-41-16-594925171Z_3416193_i2710-w2-b00-2dgs-100-v1.job"]}}