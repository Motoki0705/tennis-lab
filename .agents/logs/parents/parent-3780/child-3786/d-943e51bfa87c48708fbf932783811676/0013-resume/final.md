ボール2D、イベント、終了原因の注釈を、全視点を使う1クリップ1回のCodex実行にまとめました。失敗時は途中結果を残して1回だけ再試行します。2回とも失敗したクリップがあれば、ほかのクリップの処理を終えてから、三角測量の前で停止します。

ローカルコミット `08a6575dc132f266d098ce438ff1d0a4f117adfe` で合成テスト4件とコミット時のRuff・mypyが通りました。#4033で報告された選手ID公開の停止を修正し、実際の公開処理を通すテストで確認しました。人の確定勝者がない場合は `winner_team: null`、`winner_consistency: conflict` を保存します。[PR #3989 の進捗記録](https://github.com/Motoki0705/tennis-lab/pull/3989#issuecomment-7550911028)

push前の規約テスト、影響範囲の回帰テスト、保存済みの再構成を使う実データ3クリップの注釈を独立ジョブに登録しました。結果を受け取ったら、既存注釈へのアクセスの有無と品質比較を確認し、元動画から目録までの通し検証に進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T122447Z_bb1c97cd385f_i3786-combined-annotation-prepush","20261209T122447Z_466bb954d818_i3786-combined-annotation-regressions","20261209T122447Z_230c654a15a5_i3786-combined-annotation-three"]},"pr":3989,"head":"dc6f5bea1d8768742f1d7bdaeb1017ef793e8a10","verification":[{"status":"passed","summary":"ローカルコミット08a6575dc132f266d098ce438ff1d0a4f117adfeで合成テスト4件に合格（28.28秒）。3並列・再試行・再開、選手ID公開、目録、プロセス終了を確認"},{"status":"passed","summary":"同コミットでpre-commitのRuff・mypyに合格"},{"status":"not_run","summary":"修正版で元動画から目録までの通し検証は、3クリップの注釈結果を確認した後に実施"}]}