SSH 監視は終了値255で切れましたが、**LSF 3544 は実行を継続**していました。再接続後に LSF の `RUN`、Drive の稼働記録、サーバー側の終了監視を確認し、同じジョブの結果回収を再開しました。

同時4件・MTP 無効の計測では、バッチ上限8,192で **332.79 token/秒**、4,096で **336.40 token/秒**でした。実測同時件数の中央値は両方とも4、プリエンプションは0件です。MTP 1でも KV 容量286,264トークンを確保し、速度計測中です。

映像展開後の64件は、自由生成が最長3,821・中央値2,219、tool call が最長4,012・中央値2,410で、4,096超は両形式とも0件です。思考・自由生成64件の結果を照合してから、思考・tool call に進みます。実行 HEAD は `7d5892f6dc30ad50e3e32a10fe5286a7e573c0e4` です。 [Draft PR #3479](https://github.com/Motoki0705/tennis-lab/pull/3479)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T125841Z_84d0c4eed468_m5-3478-thinking-free-b4-read"]}}