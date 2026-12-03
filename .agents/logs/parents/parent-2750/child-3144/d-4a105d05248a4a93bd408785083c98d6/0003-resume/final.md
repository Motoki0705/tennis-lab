`event-vlm-sft-v1` を生成し、A1 3,349件、A2 22件、val 848件、test 664件を固定しました。版内3,521ファイルと明治の参照窓4,392本のSHA-256が一致し、split間の衝突とval/testの教師は0件でした。可変PTSの15窓も再生成で一致しました。

4モデルの実測100条件ではA2が最大4,543 tokenで、8,192超過は0件でした。関連回帰822件、固定processorテスト12件が通過しました。少数クラスは、各クラス30/20/20接触を目安にするとtrain 90・val 87・test 89接触が不足します。競技別の内訳と試算は[データカード](https://github.com/Motoki0705/tennis-lab/blob/05f190e8bd65a455d749a9861ee50d080e48dfc3/knowledge/runs/run-i3144-event-vlm-sft-v1/DATA_CARD.md)に記録しました。

データカードと検査記録を含むHEADは `05f190e8bd65a455d749a9861ee50d080e48dfc3` です。push前規約テストの結果を受け取り次第、ready PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T132937Z_ff1a36510f2a_i3144-sft-prepush"]}}