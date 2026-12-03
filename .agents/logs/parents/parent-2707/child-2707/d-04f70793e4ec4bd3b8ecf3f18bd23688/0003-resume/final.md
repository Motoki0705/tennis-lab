`codex/parent-2707-issue-2707-primary` を push し、リモートの HEAD が `e32943fe9033e9a4b11445e5dc8c4374fa0f9f73` と一致することを確認しました。同じ HEAD の pre-push 規約テストは、指定のローカル job で **212件通過**しました。所要は229.55秒です。 [コミット](https://github.com/Motoki0705/tennis-lab/commit/e32943fe9033e9a4b11445e5dc8c4374fa0f9f73)

共有 queue の実行・待機が0件で、RTX 5060 Ti に実行中のプロセスがないことを確認し、単フレーム対照8条件の速度計測を `--resource all` で登録しました。各条件で定常300フレームと長系列1,288フレームを計測します。出力先は `outputs/meiji-temporal-detr-detection/speed-e32943fe9033` です。計測結果は完了通知後に照合・集計します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203851604926576319_2026-12-01T18-06-35-073423680Z_1743818_temporal-detector-baseline-speed.job"]}}