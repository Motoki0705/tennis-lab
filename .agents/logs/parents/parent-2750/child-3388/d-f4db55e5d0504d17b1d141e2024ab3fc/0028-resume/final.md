M4 非思考の同じ val 64件で、4設定とも LSF 3484 と厳格採点が64/64件一致しました。全件 `parse_error` での一致です。同時8件・バッチ上限16,384・MTP無効が、モデル読み込み込みで627.10秒と最短でした。生成文は43/64件が完全一致し、64/64件が停止トークンで終了しました。準備・推論の処理量は、3484の同じ64件への配賦値に対して2.74倍でした。[計測記録 #3388](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7399324882)

この設定で、`xhigh`・生成上限65,536の思考64件の投入処理を開始しました。監視ジョブは登録済みで、LSF番号は発行待ちです。評価 HEAD は `47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9` です。[draft PR #3473](https://github.com/Motoki0705/tennis-lab/pull/3473)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T024313Z_c580e12c5378_eval-3388-watch-m4-thinking-65536"]}}