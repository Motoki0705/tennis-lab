[#3708](https://github.com/Motoki0705/tennis-lab/pull/3708) の指摘1〜6を修正しました。ローカルHEADは `dab8fd8451a51102aeda28e8e0fc4b981a20740c` です。

前回失敗した6件と継続起動の2件が通過しました。同じHEADで、実機systemdの隔離試験と実stateの写し（親台帳91件・進行306件）に対する `runtime.verify` も通過しました。検査前後で写しのファイル件数とSHA-256が一致しています。

回帰一式とpush前の規約テストを独立ジョブに登録しました。両方の成功を確認してから同じPRへpushし、指摘別の対応表と実測をPR本文に追記します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T091655Z_42b4232a294f_3704-review-prepush","20261207T091656Z_20c1673e5dba_3704-review-regressions"]}}