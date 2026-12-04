変更後の外部計時は、記録なし **8.562秒**、記録あり **8.618秒** で、平均差は **+0.66%** でした。順序を入れ替えた4組すべてで差は2%以内です。変更前の平均差は+54.16%でした。

`recording.json` のキーは変更前後で一致しました。固定mainの `clip_027` は現HEADで `cached` となり、artifact ID・execution key・配列5ファイル・記述JSON・store indexが一致しました。

検証HEADは `c4871df9e583a9be5b8aa778f50d838e6de35de4` です。同じHEADのpush前規約試験を登録しました。pushとready PR作成はその結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T181739Z_aa37e5249cec_prepush"]}}