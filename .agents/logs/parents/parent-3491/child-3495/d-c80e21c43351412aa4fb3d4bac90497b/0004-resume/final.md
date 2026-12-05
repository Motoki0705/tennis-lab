E006 で、clip_049 の195フレームの直前に、第1サーブのフォルト後の打球があったと確認しました。得点判定から除外された194フレームの打球が、E002 では飛行区間の検査にも使われていませんでした。観測済みの2カメラだけで再計算すると残差は **0.257 m → 0.101 m** に縮み、推定座標を含む4視点の三角測量も外れ幅に影響していました。 [接触と軌道の診断](https://github.com/Motoki0705/tennis-lab/blob/fa08b5114718dd30bb22b678a84719623930f6ab/outputs/e006/diagnosis.json) · [カメラ別の検証](https://github.com/Motoki0705/tennis-lab/blob/fa08b5114718dd30bb22b678a84719623930f6ab/outputs/e006/camera-support.json)

時刻不確実性が記録されていない除外接触は、前後の採用接触で挟まれる区間全体を保留します。このフレームは実データの再生で `flight_gap_contact_possible` になりました。train の B5 全9条件で、発行した位置範囲は削除前の測定値を **100%** 含みました。ε=0.12 m では削除された実測1,152件中704件に範囲を発行し、ε=0.18 m では695件に発行しました。

実験 commit `fa08b5114718dd30bb22b678a84719623930f6ab` で単体テスト215件と pre-commit が通りました。両モードで2段階の M4 と無介入の M1〜M3 を計測中です。結果を確認してから push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T005946Z_c8c80b75eeaf_e006-safety-margins-train"]}}