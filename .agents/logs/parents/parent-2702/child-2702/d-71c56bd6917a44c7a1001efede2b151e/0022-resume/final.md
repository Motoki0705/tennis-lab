[summary.md](https://github.com/Motoki0705/tennis-lab/blob/d7a5b2692659cd6460123bbb45079a7324910466/knowledge/summary.md#L75) の速度候補を RF-DETR-L PT16/TRT16 に修正し、TRT16 の P50 26.43 ms/画像を明記しました。node 000011 と差分全体を照合し、ECDet の候補と ECPose の速度・OKS の評価も引き継いでいます。

修正 HEAD は `d7a5b2692659cd6460123bbb45079a7324910466` です。knowledge 検証は840 nodeでエラー・警告ともに0件、関連テストは4件通過しました。pre-commit の Ruff と mypy は対象ファイルなしでした。この HEAD の pre-push 通過後に push し、PR #3197 の完了条件5に node 000012 のリンクを追加します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T063720Z_03cf6b07ece2_codino-summary-rfdetr-prepush"]}}