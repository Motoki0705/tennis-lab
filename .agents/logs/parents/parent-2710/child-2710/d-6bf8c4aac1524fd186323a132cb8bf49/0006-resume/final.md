雨・霧のMPMはTaichiの予約4 GiBで各16 tickを完走しました。最大粒子数は各320、GPU総使用量の最大サンプルは各4.50 GiBでした。全tickのハッシュ、粒子ID、前tickとの対応、速度の有限性をSDS入力側で確認しました。

B00の診断用TSDFは429視点を融合した後、ホストRAMの空きが1.73 GiB、swap使用が8.0 GiBに達し、メッシュ抽出中に停止しました。同じ視点順と設定でRGB-Dを1視点ずつ融合する経路を追加しました。CPU試験では4,500頂点、8,732面と頂点色が既存経路と完全に一致しました。 [2DGS fork `00d16ae5e9b2e25d8d71f0658cc53260bdda77c6`](https://github.com/Motoki0705/2d-gaussian-splatting/commit/00d16ae5e9b2e25d8d71f0658cc53260bdda77c6)

雨・霧それぞれの小型Video-SDS（5フレーム、352×240、3更新）とTSDF再試行を投入しました。累計GPUキュー占有は342.446秒（0.09512 GPU時間）です。本番形状のVideo-SDSと費用は未確定です。

CPUテスト15件とナレッジ検証が通過しました。ローカルHEAD `3d9f23102d984f1c1285392f15d34e19f203a085` のpre-push検証を起動済みです。公開HEADは `aa52e751bcb1f1a7831a3f733383447922fe8aff` で、今回の診断結果はPR本文に追記しました。 [Draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203808697816705422_2026-12-02T06-01-42-183294577Z_3643664_i2710-w2-sds-small-rain-v1.job","0-8203808697293146537_2026-12-02T06-01-42-706853462Z_3643807_i2710-w2-sds-small-fog-v1.job","0-8203808696798083230_2026-12-02T06-01-43-201916769Z_3643661_i2710-w2-b00-tsdf-100-stream.job"]}}