`eval-3585` の bootstrap が完了し、[PR #3596](https://github.com/Motoki0705/tennis-lab/pull/3596) の HEAD `6690cddffcf04bc3f0fff53513e67885c243aabd` と環境入力が一致しました。

CPU LSF 3575 は、M2 の重み 2 ファイルの参照切れで資産検証に失敗しました。既存の重み実体を新 root にハードリンクし、両ファイルが参照できることを確認しました。重みと val 梱包の SHA-256 は CPU LSF **3576** で照合中です。照合後に GPU スモークへ進みます。[実行記録](https://github.com/Motoki0705/tennis-lab/issues/3585#issuecomment-7438121271)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T123910Z_ded2c4417e35_i3585-verify-reused-assets"]}}