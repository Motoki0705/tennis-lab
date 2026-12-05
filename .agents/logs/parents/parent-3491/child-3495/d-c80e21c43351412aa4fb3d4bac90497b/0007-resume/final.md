E011 の統合コミット `5205bb95b17b3a6e05179e195c45437dad2d33e2` に、指定の main・E007・E008 を取り込みました。評価入口は、軌道誤差 ε=0.12 m、`one_point_per_clip`、E008 の着地判定余裕 0.12 m を記録します。pre-commit と対象テスト246件が通りました。

train の両モード・全28条件と公式 `compare` を実行中です。E4 ±1 フレーム・seed 43 では、対照で誤確定した点と項目を照合する追加検証も投入しました。結果受領後に単独実験との寄与差と全条件の誤確定を確認し、push します。

E009 の作業中コミット `ca7512f146a2ad9cc4b39144ec9f75b22aa05b20` とのマージ試算では、`evidence.py`、`rules.py`、`sequence/baseline.py`、`sequence/observations.py` に競合が出ました。`build_graph` と評価入口の開始エンド判定は自動マージされるため、両方が同じ接触時刻を使うことを取り込み時の確認項目に含めました。[E009 取り込み前の確認](https://github.com/Motoki0705/tennis-lab/blob/5205bb95b17b3a6e05179e195c45437dad2d33e2/outputs/e011/e009-preflight.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T015625Z_61b657f966c8_e011-combined-train","20261205T020015Z_dd307e8a7491_e011-wrong-fact-audit"]}}