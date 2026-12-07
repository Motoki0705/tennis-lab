実用差分の112セルは、旧版・新版の分子 ID、分母、計測値の和から値を再現し、採否が変わったサンプルまで特定しました。reviewed_sequence は56セルで分母に追加、annotated_sequence は37セルで追加、17セルで除外、2セルで両方が起きました。

値が消えた annotated_sequence のマッチポイント獲得率2セルは、ゲームの連続性またはスコアが未確定となり、分母が4→0と3→0になりました。`reject` 群を再採用しても値は復帰せず、`reject` 由来の24セルには含めていません。

B7 は reviewed_sequence と Auto の両方で、#3737 の固定方針が要求する台帳 SHA-256 と全入力の照合を通過しました。読み取り専用で予約トランザクションの開始直前に停止しました。予約・採点の実行件数は0件です。B2 はモードのない旧方針が両系列で拒否されることを実 DB で確認しました。

記録PRの更新版で `kg_validate.py`・`kg_repro_paths.py`・push 前規約検査と再現を起動しました。結果を受け取り次第、#3800 を push し、B1〜B9 のコマンドと結果をまとめて返します。

- 実装 [#3799](https://github.com/Motoki0705/tennis-lab/pull/3799) の公開 HEAD `c9400fcc6db349cffeceb1c6dec183e4f7032352`
- 記録 [#3800](https://github.com/Motoki0705/tennis-lab/pull/3800) の公開 HEAD `9d330813103710b4d7be523ff6a37dcf4b8152b5`、検証中のローカル HEAD `81041c53dffdfe6f7ca8b4aff6c5745c108ba572`

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T165937Z_f70cd3aa813e_issue-3752-population-record-checks","20261207T165937Z_b070d23030d2_issue-3752-population-record-repro"]},"pr":3799,"head":"c9400fcc6db349cffeceb1c6dec183e4f7032352","verification":[{"status":"passed","summary":"実用112セルの分子・分母・計測和とサンプルの採否理由を照合。値が消えた残り2セルは旧系列の得点機会が保留となり分母0になった"},{"status":"passed","summary":"固定済み2方針は読み取り専用で予約開始直前まで通過。予約・採点0件"},{"status":"passed","summary":"系列2構成でモードなしの旧方針を拒否。台帳反映・出典・GT選択の対象5件と旧世代根拠照会のPostgreSQL回帰1件に合格"}]}