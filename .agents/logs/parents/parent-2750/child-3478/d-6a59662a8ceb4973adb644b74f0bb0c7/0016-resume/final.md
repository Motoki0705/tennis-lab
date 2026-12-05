思考・tool call の64件を **LSF 3558**（run `20261204T172551Z-cdf9`）へ再投入しました。`PEND` とサーバー側の終了監視を確認済みです。前回の自由生成ジョブの終了は LSF の履歴で照合し、今回の GPU 投入は1回です。

同時3件、`xhigh`、コンテキスト69,632、生成上限65,536、バッチ上限4,096、MTP 1、base seed 0です。入力は最長4,012トークンで、全64件の生成枠を確保しています。起動時の KV 容量が208,896トークン未満なら、生成前に停止します。この境界は CPU で模擬検証しました。

#3474 の M4 4条件は、M5 と候補・入力・質問・教師が全64件一致し、思考条件の seed も一致しました。比較表には、M5 の思考・自由生成が同時4件、tool call が同時3件であることを注記します。実行 HEAD は `7d5892f6dc30ad50e3e32a10fe5286a7e573c0e4` です。 [Draft PR #3479](https://github.com/Motoki0705/tennis-lab/pull/3479)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T172550Z_c227b9ed716a_m5-3478-thinking-tool-b3"]}}