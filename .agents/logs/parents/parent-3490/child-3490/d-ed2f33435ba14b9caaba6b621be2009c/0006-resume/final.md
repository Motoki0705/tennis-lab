`eeb0970f7baf6729d9602083207dfd5d3620a51b` に、C23 の各条件の出力後に `malloc_trim(0)` を呼ぶ処理を追加しました。`replay.json` に解放の成否と、前後の現在 RSS・匿名 RSS・ファイル由来 RSS を記録します。`malloc_trim` を利用できない環境では例外を返します。関連テスト15件と pre-commit は通過しました。

修正後のランナーで `E4-5-s43` の10回連続再生、開始修正だけのコミットとの5条件×2方式の SHA-256 照合、push 前の規約テストを起動しました。受入判定にはランナーが記録した解放後の RSS を使います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T145605Z_c9e2d0043049_i3490-c23-final-rss","20261204T145605Z_cc1adcab7788_i3490-c23-final-parity","20261204T145605Z_33984ac69e8c_i3490-final-prepush"]}}