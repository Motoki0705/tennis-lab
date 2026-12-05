[PR #3615](https://github.com/Motoki0705/tennis-lab/pull/3615) の major 2件を修正し、同じブランチの `00edac64dbe8c22d1a0059f407708793ca7b0cce` にコミットしました。

旧選別 v2 と人物対応 v3 が同じ index にある場合も、人物対応の主図を描画し、距離比較の補助図だけを利用不可と表示します。球座標はカメラ・フレームで異なる値を使い、カメラ軸を反転させると保存値・読込値の検査と Blender の回帰テストが異常を検出することを確認しました。

対象回帰202件、pre-commit、固定 V6 `clip_000` の v2・v4・v5 読込が通りました。analytics と prepush の成功を照合してから、同じPRへpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T130655Z_dc7466ec861a_issue-3579-major-analytics","20261205T130655Z_0d7526747392_issue-3579-major-prepush"]}}