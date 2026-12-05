E007 の経路不成立時に、試合の全項目を `one_point_per_clip_infeasible` として保留する処理を実装しました。合成試合で、採点の分母を保ったまま M4 の保持と得点包含が0になり、正解経路が不成立となること、後続条件も採点されることを確認しました。

実行 HEAD は `f4dd3a174ac638508f480c3ecbc3d0b212f0c3ae` です。対象89テストと pre-commit が通りました。レビュー後の baseline を使う全28条件の評価・比較と、clip_041・clip_042 の再診断を投入しました。結果を受け取ったターンで採否を確認し、push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T012943Z_692db687477e_e007-reviewed-evaluate","20261205T012943Z_68a320ccb135_e007-reviewed-diagnosis"]}}