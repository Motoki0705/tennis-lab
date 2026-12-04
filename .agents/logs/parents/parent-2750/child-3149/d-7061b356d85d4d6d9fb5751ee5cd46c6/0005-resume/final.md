`curated-3149-r1` をv2で固定しました。Nは45行・6,910本文token、Mは68行・10,835本文tokenです。Mの合成は29親系列・76例で、Qwen本文の36.225%でした。出典数の基準を満たすセルはNが14/34、Mが19/34です。

最後の1バッチの審査に追加枠を使い、内部Codexの累計は808,432出力tokenでした。新規取得は0件です。候補ごとの採否、旧版との比較、6 manifestの固定値を[改修記録](https://github.com/Motoki0705/tennis-lab/blob/6e0dd14993519f8763f00af5637558986c36afc9/knowledge/runs/run-i3149-domain-corpus-fix/README.md)に残しました。

HEAD `6e0dd14993519f8763f00af5637558986c36afc9` で関連pytest 108件とpre-commitが通過し、再実行で全manifestと計測JSONの一致を確認しました。push前規約テストの結果を受けてready PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T201256Z_b72567081277_corpus-fix-prepush"]}}