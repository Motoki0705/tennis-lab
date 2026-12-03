E008 は validation の採否規則 `meiji_player_gap_heading_v1` に適格でした。90行を回収し、mesh 可用率は **+0.247389 pp**（95%区間 +0.115490〜+0.437781 pp）、消失区間は **46→13**（差の95%区間 −53〜−14）でした。向き2指標と副指標7項目の差は0です。 [全指標・単独候補との比較](https://github.com/Motoki0705/tennis-lab/blob/849cdea7e6d973dab28ce6278d59cf8aaeead43b/outputs/e008/validation.gxtvym/score-tables.md)

E005 由来の68行、E007 由来の22行、残り36,290行は、それぞれ単独候補または基準と、root・yaw・物理 heading・mask・理由コード・固定点残差がバイト一致しました。両機能を無効にした11 clipも基準にバイト一致しました。関連 pytest 142件と Ruff・mypy が通過しました。

弱い参照との差が90°以上の回収行は15/56でした。前後にも弱い参照がある51組では、90°以上は回収行・近傍とも13/51、135°以上は回収行4/51・近傍0/51でした。初回の品質診断はデータパスの指定で停止し、実体パスで診断だけを再実行して完了しました。物理 heading を測定できなかった `clip_045` の選手3・frame 305を含め、目視確認用の行を記録しました。 [品質の集計・目視確認用一覧](https://github.com/Motoki0705/tennis-lab/blob/849cdea7e6d973dab28ce6278d59cf8aaeead43b/outputs/e008/validation.gxtvym/quality-tables.md)

候補は `codex/parent-3277-issue-3308-e008` の `849cdea7e6d973dab28ce6278d59cf8aaeead43b` に固定しました。完全な設定、評価コマンド、SHA-256を保存しました。独立再現、目視確認、最終 test は親への引き継ぎ事項です。 [実験記録](https://github.com/Motoki0705/tennis-lab/blob/849cdea7e6d973dab28ce6278d59cf8aaeead43b/outputs/e008/E008.md)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}