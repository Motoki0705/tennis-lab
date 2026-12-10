事前検証では、質問ハッシュが64件一致し、入力ハッシュが64件異なっていました。入力ハッシュに動画デコーダの版が含まれるため、作業用のオフライン環境を保存済み評価と同じ PyAV 18.1.0 に揃えたところ、**入力・質問ハッシュが全64件で一致**しました。 [照合記録](https://github.com/Motoki0705/tennis-lab/pull/4081#issuecomment-7563589388)

独立ジョブで実デコードを確認し、通過後に同時24件・バッチ上限32,768で GPU 再試行2件を登録します。今回の切り分けは CPU 上で行いました。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T194352Z_563e35ff1105_i4067-offline-pinned-decoder-media-retry"]},"pr":4081,"head":"b769713d65911d96d8ff3a9324df82387a9e28b3","verification":[{"status":"failed","summary":"初回のCPU事前検証は動画デコーダの版違いによる入力ハッシュ差で停止"},{"status":"passed","summary":"保存済み評価と同じPyAV 18.1.0で、val64件の入力・質問ハッシュの一致を確認"},{"status":"not_run","summary":"全64件の実デコードを確認後、各モデル1回目のGPU再試行を予定条件で登録"}]}