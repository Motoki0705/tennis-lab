PR [#3156](https://github.com/Motoki0705/tennis-lab/pull/3156) の major 5件を同じブランチで修正しました。ローカル HEAD は `63083db51291518e6e24e42d74869a7af857c5b9` です。

固定入力の読み替わりを防ぎ、公開時には現在のコードとモデル資産から身体各段の実行キーを再計算します。自動連結は `match_default` の全設定と GT の追跡一式を照合します。監査には分母付きの実測率・反転・欠落・GT照合を追加し、比較動画の矢印は配置済みの身体正面を示すようにしました。

現在の HEAD で関連テスト43件と pre-commit が通過しました。既存の作業版でも3クリップの監査集計を確認しました。映像が HMR2 の前後2回の照合の間だけ入れ替わって元に戻る場合の制約は README に記載しました。

69クリップの CPU 準備と push 前の規約テストを登録済みです。完了結果を受けて GPU 段の再計算、CPU 配置、作業 store での組立・再検証と監査を続けます。push と PR・#3113 の更新はその検証後です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T003437Z_4dac9e4df940_i3113-round1-final-prepare","20261202T003437Z_835a7228463b_i3113-round1-prepush"]}}