M4 非思考4件の再投入と Drive 監視を独立ジョブに登録しました。評価 HEAD は `35fe95529db7c31462418cdcbab268bacdcda430` で、入力と生成設定は LSF 3499 と同じです。試行専用の監視ラッパーは venv の Python 3.11.15 を明示し、実行ファイルの欠落と版違いの両方で異常終了することを確認しました。LSF 番号は発番待ちです。

**共通の LSF 監視処理に影響します。** #3388 の LSF 3484 と 3501 は、3499 と同じラッパーで preflight を通過しました。例外が起きるタイミングは CPU で再現できましたが、成功したジョブのパイプの時系列は記録されていません。LSF 3493 と #3478 の CPU ジョブは直接起動でした。#3478 の GPU 起動経路は未確認です。[経路の照合記録](https://github.com/Motoki0705/tennis-lab/pull/3477#issuecomment-7400269275)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T033935Z_c8d8a1e4c429_meiji-3474-smoke-py311"]}}