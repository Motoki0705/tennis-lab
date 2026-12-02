改訂版v2は1,347窓・23.99 GBで、4,536ファイルのSHA-256照合が通過しました。旧版と全窓レコード・MP4全4,392本が一致し、前2秒・後3秒を維持できています。trainの教師シートは2回生成して全3ページが一致しました。

push直前にmainとのストレージ登録表の競合が見つかり、両方の登録を保持して解消しました。新HEAD `86ede15c951951db3542fa165d54b8830f3b94a6` で関連pytest 43件、pre-commit、knowledge検証が通過しました。生成に関わるコードとtrainの集計結果も、改訂版の生成時と一致しています。

新HEADの規約テストを登録済みです。成功確認後に同じ [PR #3187](https://github.com/Motoki0705/tennis-lab/pull/3187) へpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T005845Z_d57017478b68_i3135-review-merge-prepush"]}}