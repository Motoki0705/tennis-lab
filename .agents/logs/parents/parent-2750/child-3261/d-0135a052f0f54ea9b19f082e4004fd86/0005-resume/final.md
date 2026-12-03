[PR #3266](https://github.com/Motoki0705/tennis-lab/pull/3266) のmajor対応を `59aac85b40f328a25f2984976c73cd15fe5d304b` にコミットしました。push前の規約テストが実行中です。

- Rubricで全件審査と群標本による層単位の受入を定義しました。標本外の行には所属層の受入結果を適用し、規則の適用判断を含む章節と高リスク群は全数を出典照合します。
- #3275が使う広い本文の行は `admission_layer="wide_text"`、`audit_level="group_sampled"` です。両項目を非nullでJSONL・Parquetに保存し、v2 manifestにも記録します。既存版は `TrainingRowV1` で明示的に読みます。並行する #3149 fixerの `curation_baseline.py` も、統合時にv1の読取をこの型へ切り替える必要があります。
- 収集監査CLIから旧 `LIMITS` を削除しました。旧再現コマンドの `--stage` は受け付け、実測件数を報告します。

関連pytest **91件**（3.67秒）とpre-commitが通過しました。既存N版77行・M版96行はバイト単位で再現し、保存済みの保持率も一致しました。規約テスト通過後、同じPRへpushして実行証拠を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T143942Z_c597f0505936_dapt-major-prepush"]}}