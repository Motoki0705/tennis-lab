micro-batch 2 の LSF 3522 は、学習開始前の CUDA 確認で `run_storage_error`（終了値 1）になりました。GPU の確保は 41 秒、学習更新と checkpoint は 0 件です。 [失敗記録と SHA-256](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7405629310)

meiji-ia の Python 3.6.8 で `_fileobj_to_fd: ValueError` を CPU だけで再現しました。#3232 の既存修正を使うと、同じ再現で終了値 0 と標準出力を取得できました。 [既存修正](https://github.com/Motoki0705/tennis-lab/pull/3232)

委任で定めた分岐の範囲外のため停止しました。共通ラッパーへの修正の取り込み方と、同じ BF16・micro-batch 2 条件での再投入を判断してください。学習 HEAD は `38022b9d39c583a2115ff92f8e03e9ab80aae66b` です。 [PR #3452](https://github.com/Motoki0705/tennis-lab/pull/3452)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}