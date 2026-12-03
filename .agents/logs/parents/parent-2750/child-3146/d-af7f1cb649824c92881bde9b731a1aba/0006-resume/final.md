`curated-3146-v2` を生成し、[PR #3248](https://github.com/Motoki0705/tennis-lab/pull/3248) をreadyで作成しました。HEADは `d215e8367cb4c48b66ee42287bcad295c2c49101` で、CIは実行中です。

clean層は124章節、knowledge層は48知識IDです。独立検査を通過した教材120文をM版に採用しました。

| 版 | 自然文 | 合成 | Qwen3.5-4B本文token |
| --- | ---: | ---: | ---: |
| N | 79行 | 0行 | 20,489 |
| M | 75行 | 24行 | 25,260 |

両版は同じ19原資料群を使い、M版の合成比率は20.000%です。規則版が未確定の5セルと資料不足の8セルを記録しました。一般規則の学習行は0件です。 [整備・計測記録](https://github.com/Motoki0705/tennis-lab/blob/d215e8367cb4c48b66ee42287bcad295c2c49101/knowledge/nodes/event_vlm/000003-run-i3146-tennis-domain-corpus-curation.md)

関連pytest 63件、pre-commit、push前検査223件が通過しました。5つのmanifestは再生成でSHA-256が一致しました。教材生成・独立検査14回は上限内でしたが、生成終了後の調整を含む累計はcache込み入力92,236,802 token、出力876,455 tokenで、両上限を超えました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}