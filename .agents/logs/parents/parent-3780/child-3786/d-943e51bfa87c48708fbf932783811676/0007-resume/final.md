停止原因を再現しました。OpenCVで色変換した親から `fork` した子が `cv2.setNumThreads(1)` で止まり、`spawn` では終了値0でした。

3クリップから求めた共有コートの行列は4カメラすべてで採用されていました。ドリフトを観測できなかった7組は、現行 `match_001` の同じカメラ・フレームと一致しました。修正版では現行と同じ5フレームを計測し、12組すべてが既存の採用条件を満たすことをCodex呼び出し前に確認します。

ローカルの `906d7cd1b83a6313aeee9d83005fb5b1a23a8f96` に、`spawn`、段ごとの期限、採用中のファイルだけを公開する処理をコミットしました。関連テスト4件とpre-commitが通りました。中断後の再開で古い世代とロックが公開先に残らないことも確認しました。

[PR #3989](https://github.com/Motoki0705/tennis-lab/pull/3989) に経過を記録しました。独立ジョブの結果を受けて、修正版のpushと実データの全工程に進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T235403Z_307652aaa9cc_i3786-match-publication-prepush","20261208T235403Z_24b73252b607_i3786-shared-court-spawn","20261208T235403Z_8a23947df96d_i3786-match-publication-regressions"]},"pr":3989,"head":"33522df18fed688e51cae4e6dd20cf3abc92b1ad","verification":[{"status":"passed","summary":"OpenCVの色変換後にforkで停止を再現し、同条件のspawnでは終了値0"},{"status":"passed","summary":"旧CPU試行で共有コートの行列を4カメラで採用。埋め込み診断の観測不能7組は現行match_001とカメラ・フレームとも一致"},{"status":"passed","summary":"ローカル修正版906d7cd1の関連テスト4件とpre-commitに合格。期限超過と中断後の公開成果物を確認"},{"status":"not_run","summary":"修正版の実データ全工程、Codex注釈、目録・形式・品質の照合は、全12組のCPU確認とローカル検証の結果待ち"}]}