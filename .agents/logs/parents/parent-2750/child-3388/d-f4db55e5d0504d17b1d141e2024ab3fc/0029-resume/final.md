M4 思考64件の投入 `20261204T024255Z-4903` は、meiji-ia の作業ツリー準備でタイムアウトしました。終了値は1で、LSF番号は発行されず、推論と保存は0件です。思考トークンの分布と val 全件の所要時間は未計測です。[失敗記録 #3388](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7399769407)

非思考64件では厳格採点が64/64件一致し、同時8件・バッチ上限16,384・MTP無効が、読み込み込み627.10秒で最短でした。生成文の完全一致は43/64件です。HEAD は `47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9` です。[計測記録](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7399324882) · [draft PR #3473](https://github.com/Motoki0705/tennis-lab/pull/3473)

この投入失敗は委任時の再試行条件に含まれていません。以前の実行から固定サブモジュール4件のコミットを再利用できることは確認済みです。作業ツリーの準備を先に検証し、同じ64件・上限65,536で一度再投入するか、親の判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}