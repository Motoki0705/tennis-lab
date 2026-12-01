mainの `.sequence` が115だったため、D0ノードを **114 → 116** に振り直し、`.sequence` も116に更新しました。ローカルHEADは `cb69967b979a768b15659d02ed6845cb4b9d7f5d` です。採番行を除くノード本文と再現用ファイルの一致を確認しました。

新HEADのknowledge検証はエラー・警告0件、再現パス検査は639参照すべて通過しました。mainの取り込みでBlender exportなどのソースに差分があったため、記録に対応する固定ソースでCPU再現を起動しました。結果を受け取ってから、同じPRへpushし実行証拠を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T101455Z_09cc2f100380_i2852-d0-verify-node116"]}}