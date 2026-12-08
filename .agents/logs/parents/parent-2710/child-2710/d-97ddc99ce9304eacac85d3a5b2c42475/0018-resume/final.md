4 workerの短縮比較、本番fit、実valの3件を依存付きで登録しました。4 workerの比較だけホスト上限を10 GiBに設定し、前回完走した0 worker側の計測票を再利用します。固定重み・10 batchの入力ハッシュ・全指標が完全に一致すれば、5条件共通の0 worker設定で本番fitへ進みます。本番fit・実valの上限はホスト8 GiB、GPU 13 GiBです。

CPUテストは31件合格（9.01秒、5件増）。実装HEAD `9b78be55eb12e1c34561013779287225aceef69a` はpush前検証中です。成功後にpushし、PR本文を更新します。 [PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T181734Z_8df2789688a9_court-weather-sun-prepush-serial-fit"]}}