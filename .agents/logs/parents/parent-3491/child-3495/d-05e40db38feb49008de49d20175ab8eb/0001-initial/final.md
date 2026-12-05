E008 は train の局所保留22点を点別に照合しました。候補規則で変わったのは `clip_050` の1点です。着地候補の最小ライン余裕は 0.1245 m で、3D バウンドから反対側の返球まで実測が連続していました。較正値 0.12 m を使うと、局所判定は勝者 −Y・`net_error`・決め手 e014・終端 e015（752フレーム）となり、得点台帳と参照 v2 に一致しました。全試合 DP はこの点の A/B 勝者を既に確定しているため、改善候補は M3 です。[22点の分析](https://github.com/Motoki0705/tennis-lab/blob/79c6c604a85a3be2c14df5baee201c7e8e6c7c3f/outputs/e008/hold-analysis.md)

候補差分のプレビューで関連テスト63件が通りました。初回の baseline は、私が追加した保存時検査が train のみを集計した `overall` 欄を拒否し、結果を保存できませんでした。検査を修正し、固定 HEAD `79c6c604a85a3be2c14df5baee201c7e8e6c7c3f` で再測定を投入しました。再測定を既存記録と照合した後、候補をコミットし、両モードの全劣化条件を評価します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T010748Z_5b594176f109_e008-baseline-train-retry"]}}