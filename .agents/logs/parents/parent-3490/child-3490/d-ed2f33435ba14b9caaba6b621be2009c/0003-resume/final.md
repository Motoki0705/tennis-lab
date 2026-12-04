同じ `E4-5-s43` を1プロセスで20回再生するジョブを2本起動しました。実行 HEAD は `3380b83b303e6e908d44f5c5154cc32ae22e89a6` です。

- 診断ありの再生では、各回の `tracemalloc` スナップショット、GC 後の型別オブジェクト数、`malloc_trim(0)` 前後の RSS を記録します。1回目と10回目の割り当て差を traceback 別に集計します。
- 診断なしの再生では、GC やトリムを追加せず、20回目までの RSS の推移を確認します。受入基準の5%は維持します。

今回の変更は作業用の計測スクリプトだけです。追加修正の試行は0回です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T094925Z_1f7cab0ff208_i3490-c23-heap-profile","20261204T094925Z_c87ce1dfd20f_i3490-c23-untrimmed-twenty"]}}