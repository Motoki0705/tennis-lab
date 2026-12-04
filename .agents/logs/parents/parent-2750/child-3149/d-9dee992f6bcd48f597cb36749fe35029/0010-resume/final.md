`curated-3149-r2` の6 manifestはすべて指定のSHA-256と一致しました。rubric v2は前回と同じ版です。保存shardから、Nは35行・5,652 Qwen本文token、Mは55行・8,596 token、合成は21親系列・56例と確認しました。 [manifest固定値](https://github.com/Motoki0705/tennis-lab/blob/411fff37c63c6b9f069a05eac59779198a5b5b28/knowledge/runs/run-i3149-domain-corpus-review/revision-2-manifest-pins.json)

固定48件は、本文一致3件、改稿候補8件、候補なし37件です。改修担当の対応表に加え、同じ出典箇所と主張を持つ合成候補3件を独立判定に渡しました。新規24件は除外14件・保留10件で、判定競合2件と判定なし5件を含みます。過去の標本とのID・本文の重複は0件です。抽出seedは `314905`、標本SHA-256は `923e374dc200b4e3709e984d82af3d517812c7a5dc620df3a5e920bec5d4aa92` です。

採用全91件と除外側24件の二重判定を起動しました。先行して、保存55行と監査対象115件を固定評価資産と照合し、該当0件を確認しました。判定役の実測費用、ゲートの裁定、3版比較、全ゲート通過行だけを残した試算は、判定結果の受領後に確定します。

準備コミットは `411fff37c63c6b9f069a05eac59779198a5b5b28` です。関連pytest 95件とpre-commitが通過し、Round 2のレポートも同じSHA-256で再生成できました。draft PR #3256へのpushはRound 3の裁定と検証後です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T010420Z_11507196f6fc_corpus-review-round3-judge"]}}