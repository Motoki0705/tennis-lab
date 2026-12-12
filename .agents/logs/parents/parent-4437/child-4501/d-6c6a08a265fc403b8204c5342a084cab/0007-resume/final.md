統合先 `20196daa4` で削除対象の参照は0件でした。注釈・sceneの71件は再実行で終了値0、全件合格です。初回のシェル終了値との食い違いも含め、[PR #4546に記録しました](https://github.com/Motoki0705/tennis-lab/pull/4546#issuecomment-7656490088)。

Hydra 4構成とCPU各1更新の検証、統合先と直前のmainの全体CI比較を独立ジョブに登録しました。再開後に失敗差分の原因を確認し、PRへ結果を追記します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T172734Z_616a983f4e2f_i4501-merge-cpu","20261212T172734Z_ef003aecf96b_i4501-merge-ci-compare"]},"pr":4546,"head":"9159660db69dccc867fef6e006c489add95aadfe","verification":[{"status":"passed","summary":"統合先20196daa44c3276b8f1438cb4d7c9a5812229a70でPR本文のrg 2本とも該当なし"},{"status":"passed","summary":"統合先で小型ConvNeXtの注釈統合8件、B1・B2を含む注釈関連の検証とsceneを合わせて71件合格。再実行でpytest終了値0、28.66秒"}]}