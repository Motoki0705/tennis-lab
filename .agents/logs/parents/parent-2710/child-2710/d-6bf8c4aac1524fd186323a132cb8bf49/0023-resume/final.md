[draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233) を更新しました。HEAD は `fcec2e0c2cbc2c5b469f927d4371225e34dd20a6` です。

- **霧**は333更新のチェックポイントから再開し、LSF `3564` のstep 375をDriveとSHA-256で照合しました。最終区間 `3566` は依存付きで待機中です。連続してGPUを確保できれば、完了見込みは10:26〜10:42 JSTです。独立監視jobは `20261205T000555Z_da515133dd04_i2710-w2-lsf-production-sds-recovery` です。
- **雨**はLSF `3563` で2更新を完了し、3更新目のVideo-SDS RGB勾配検査で停止しました。ログでは勾配の欠落・全ゼロ・非有限を区別できません。再開用チェックポイントがないため、後続 `3565` をGPU割当前に取り消しました。**固定条件のまま3更新目の原因を切り分ける診断を再投入してよいか、親の判断が必要です。**
- **QA**はMPM 4件が各500 tickを完了し、全2,000ファイルのSHA-256を照合しました。no-editの32枚はA0とバイト一致し、共通幾何QAは88／88交点、追加欠測0、変位p95 0.000 pxでした。編集付きQA、rollout、1,024枚生成は未実施です。

A100の3更新smokeは雨4.719〜4.771秒／更新、霧7.270〜7.329秒／更新でした。累計占有は手元 **1.35101 GPU時間**、終了済みA100枠 **0.83917 GPU時間** です。霧の333更新時点からの残費用は **1.20〜1.46 A100 GPU時間** と見積もりました。雨を含む残りの本番総費用は未確定です。 [測定値と実行記録](https://github.com/Motoki0705/tennis-lab/blob/fcec2e0c2cbc2c5b469f927d4371225e34dd20a6/knowledge/runs/run-court-weather-sun-letitsnow/cost-evidence.json)

固定forkは [SDS `121dd332e68f4f4a9e4506edcc2a42bcf09df194`](https://github.com/Motoki0705/let-it-snow/commit/121dd332e68f4f4a9e4506edcc2a42bcf09df194) と [手元の静的学習・MPM `ecc27a60cd724fd6f38284cbfd9483dcd72ab5c0`](https://github.com/Motoki0705/let-it-snow/commit/ecc27a60cd724fd6f38284cbfd9483dcd72ab5c0) です。CPUテスト42件、push前の規約テスト113件が通過しました。GitHub CIとKnowledge libraryは起動済みで、PR labelerは起動時エラーでした。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}