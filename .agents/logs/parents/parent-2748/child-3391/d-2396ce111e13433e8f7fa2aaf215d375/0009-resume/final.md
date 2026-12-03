C20 の推定比較を再開するジョブを1回投入しました。確認済み16条件と17条件目の凍結版をハッシュで照合し、残り69条件を1条件120秒・ピーク RSS 3 GiBの上限で比較します。両版の壁時計・CPU 秒・ピーク RSS・状態数・辺数を条件ごとに記録します。

共有 CPU 枠10枠を予約し、先行ジョブの終了待ちです。推定は直列で実行します。保存出力の再利用、最初の差分と上限到達での停止は模擬テストで確認しました。実行 HEAD は `6e779fa802ed94d309d6ec0bea60eb4ea72b094a` です。 [PR #3439](https://github.com/Motoki0705/tennis-lab/pull/3439)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T155802Z_d9d0fc9ad259_i3391-review-c20-inference-resume"]}}