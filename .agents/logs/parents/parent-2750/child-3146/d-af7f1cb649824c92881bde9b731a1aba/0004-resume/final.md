`curated-3146-v2` のclean・knowledge・training層を生成しました。知識48 IDを確認し、独立検査を経た教材120文をM版に採用しました。再実行で5つのmanifestのSHA-256が一致しました。 [整備・計測記録](https://github.com/Motoki0705/tennis-lab/blob/f22752048d4ca8855cafc27c84931ecc0e0c6dd7/knowledge/nodes/event_vlm/000003-run-i3146-tennis-domain-corpus-curation.md)

| 版 | 自然文 | 合成 | Qwen3.5-4B本文token |
| --- | ---: | ---: | ---: |
| N | 79行 | 0行 | 20,489 |
| M | 75行 | 24行 | 25,260 |

両版は同じ19原資料群を使い、M版の合成比率は20.000%です。規則版未確定5セル・資料不足8セルを記録しました。LSUは大会限定の知識層に残し、training層の一般規則は0行です。

PR用HEADは `f22752048d4ca8855cafc27c84931ecc0e0c6dd7` です。関連pytest 63件とpre-commitが通過しました。push前の規約テストを起動済みで、その結果を受けてready PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T072146Z_cdb39580cfe5_tennis-corpus-curation-prepush"]}}