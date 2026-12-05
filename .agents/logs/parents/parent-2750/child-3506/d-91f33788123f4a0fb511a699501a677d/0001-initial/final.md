#3506 の本番前検証を、meiji-ia の A100 排他枠に各4件投入しました。確認時点では両ジョブとも `PEND` です。[投入記録](https://github.com/Motoki0705/tennis-lab/issues/3506#issuecomment-7410320221)

| 条件 | LSF | Run ID |
| --- | ---: | --- |
| 非思考、同時8件、temperature 0 | 3538 | `20261204T113242Z-099d` |
| 思考、同時32件、xhigh、生成上限65,536、seed 0 | 3540 | `20261204T113450Z-5353` |

実行 HEAD は `eef420eb313c09f2b74333edd58f40a506b0ae0a`、ブランチは `codex/parent-2750-issue-3506-primary` です。既存の val 専用梱包の manifest と848行を照合し、既存の CLI テスト3件が通過しました。

両ジョブの終了後に、停止 token、単一の `submit_contact`、思考終了後の改行2つ、特殊 token と反復の有無を生出力で確認します。全848件の本番と記録PRは関門の判定待ちです。指標、SHA-256、GPU時間、セッションのトークン数は未集計です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T113240Z_bb463b7c29cd_i3506-m4-gates"]}}