S1のGPU fixtureは全段階を通過しました。影の3,720点がCPU参照と一致し、checkpoint読込時は保存テンソルとAdam状態が完全一致しました。

実B00ではジオメトリ16更新、材質8更新、4視点の描画まで完了しました。**4視点すべてで太陽可視率と直射成分が全画素ゼロ**だったため、実B00での太陽光QAは未達です。影mapの受光範囲と短時間学習のジオメトリの影響は未分離です。 [実測と出力ハッシュ](https://github.com/Motoki0705/tennis-lab/blob/3f284f0b0dfbf450165a4cdc3730742825bb897c/knowledge/runs/run-court-weather-sun-gsir/smoke-evidence.json)

GPUキューの累計占有は311秒、カード全体のピークは1,155 MiBでした。本番の粗外挿は**約8.77 GPU時間**で、S1の90分枠を超えます。本番準備・32視点QA・1,024枚生成は未投入です。S1を継続する場合は、影mapの受光範囲の見直しとGPU配分の再判断が必要です。

記録HEAD `3f284f0b0dfbf450165a4cdc3730742825bb897c` でpre-push 113件が通過しました。 [draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) · [GS-IR固定commit](https://github.com/Motoki0705/GS-IR/tree/0bc06d593a15ab410ef8844f79de99251e1c5ca5)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}