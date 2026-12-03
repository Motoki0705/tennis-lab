主条件の val では、得点後の正解包含が1/11から11/11に増え、候補数は規則のみの対照に対して中央値0.81%でした。誤確定は0件です。逆向き照合で新たに正しく確定した勝者エンドは1件で、採用基準の2件には届きませんでした。

この判定と重みを `13e81bc66cad12188d24f9a757c9c22dc7a652b6` に固定し、test の一度限りの採点と診断条件の比較をローカルジョブに投入しました。事前計画は `c1752ec4ba17d06ea3b7152560afab5bf7e2690b` です。main 取り込み後の knowledge 検証はエラー0件でした。 [固定設定](knowledge/runs/run-i3353-match-sequence/selection.json)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T044241Z_448522d10586_c18-frozen-evaluation"]}}