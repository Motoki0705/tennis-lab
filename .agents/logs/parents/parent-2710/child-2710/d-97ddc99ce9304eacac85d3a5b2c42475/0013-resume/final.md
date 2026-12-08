A0本番fit・実valは開始前の依存確認で停止しました。4 workerの短縮計測は、validation前のcheckpoint保存中にホストメモリが8.025 GiBに達して終了しました。0 worker側は10 batchを完走し、validation中の採取時点の最大は6.956 GiBでした。対照のvalidationが0件のため、指標の一致は未確認です。

停止時はLightningがcheckpoint全体をメモリに保持して書き出していました。CPU試験では、一時ファイルへの直接保存でテンソル値とstepが一致し、保存時のRSS増加は132.24 MiBから3.24 MiBに下がりました。[計測記録](https://github.com/Motoki0705/tennis-lab/blob/3bb08f7444e213940c6d1539360fffc8595cb8c7/knowledge/nodes/court_detection/000087-run-court-weather-sun-a0-validation-memory-20261205.md)

[PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188) に結果を追記しました。再現記録はローカルcommit `3bb08f7444e213940c6d1539360fffc8595cb8c7` に保存し、knowledge検証はエラー・警告0件、再現パスのテストは14件成功しました。

親には、8 GiBの上限を保ったままcheckpointを一時ファイルへ直接保存する方式に切り替え、同じ診断用重みで4 workerと0 workerの短縮比較を再試行するか、判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}