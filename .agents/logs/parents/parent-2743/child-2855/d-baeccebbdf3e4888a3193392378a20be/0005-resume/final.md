非劣性をペア差の95%区間上限で判定し直しました。**向きはE0維持、E3は省略、補完候補はE5**で、親の想定と一致しました。

| 構成 | 再判定 |
|---|---|
| E1 | heading中央値の上端+0.635°とP95の上端+1.778°が、それぞれ+0.5°と+1°の上限を超過 |
| E2 | 非劣性は全項目合格。主指標の上端はheading P95が+0.056°、135°以上のframe数が+3で、改善条件には不合格 |
| E4・E5 | 補完条件に合格。E5は人工欠落6・12 frameでC2選択条件にも合格 |
| E6 | 共通の非劣性と未来参照に合格。2×2の比較用として維持 |

[validation記録案](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/validation-record-draft.json) のSHA-256は `533729de3b658ffe266314e1b7ace6035ed58d0cd7c274c6b3c05dbffc1c9af0` です。比較CLIのv1照合で固定設定が一致し、E6のGP設定を変えると拒否することを確認しました。 [照合証拠](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/validation-record-draft-evidence.json) · [全判定と区間](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-record-report.md)

024 P1のf228–230の試写は13.04秒で生成し、1920×1008、60000/1001 fps、全3 frameのPTSを照合しました。f229では既定PC2の辺長中央値が端点基準の59.47%まで縮み、同じframeでE5・E6の再生成poseを確認できました。既存のBlender exportとE6 CLIのテストも3件成功しました。 [f229の試写静止画](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-video-preview/08-024-p1-blender-pc2-f0229.png)

全8窓・計544 frameの動画生成と読み戻しをCPUジョブ `20261129T093300Z_d591e384d2a3_i2855-val-review-video` に登録しました。出力先は `outputs/validation-2855/turn4-videos/` です。ジョブ結果の受領後に各MP4・連結版・静止画と実測時間を報告します。比較CLIのHEADは `dc1e2454fec9629a00b2222a51b51e19ec576d6c` で、testは未起動です。 [ジョブ実行記録](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-video-job.json) · [子issueの証拠](https://github.com/Motoki0705/tennis-lab/issues/2855#issuecomment-7253844841)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T093300Z_d591e384d2a3_i2855-val-review-video"]}}