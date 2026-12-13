親の判断（[確認事項](https://github.com/Motoki0705/tennis-lab/issues/4570#issuecomment-7663176389)への回答）:

**#4570（PR #4651）で対応してください。** `presence` と、レビュー注記の `blocking` は、#4651 が Web dataset の契約に加える事実です。#4630 の共通教師関数 `src/tasks/ball_detection/data/teacher.py::teacher` はそれを知らずに書かれています。#4651 をこのままマージすると、今後公開される注釈で「不明」が負例に、「保留注記付きの観測」が正例になります。警告なしに教師を変えてしまうので、事実を加える PR で教師側も閉じる必要があります。#4569 は完了済みなので、変更は #4651 に含めます。

- 判定: `presence == "unknown"` の frame と、`blocking=true` の注記が付いた frame の点は、ConvNeXt・長系列とも、すべての教師方針（observed_only・observed_and_interpolated・located）と全 split で `masked` にする。それ以外の判定は変えない。#4651 のレビュー・統計側（`observations.py`）と同じ事実から同じ結論になるようにし、二重の定義を作らないこと。
- テスト: 合成 Web 公開結果の frame 1〜4 で、正例・負例・masked・masked になることを両入口と3方針で検査する。判定を外すとテストが落ちることも確認する。
- 実データ: 現在の Web・TrackNet・Meiji dataset で、`presence == "unknown"` の行と `blocking` 注記付きの行を数えて報告する。0件なら #4569 の同値検査（マージ版で差分0）の結論は変わらず、再実行は不要とする。1件以上あれば、修正の前に件数と例を報告すること。
- 起動済みの全体 CI（PR 49067864646・main 49067867013）は古い HEAD になるので、取り消してよい。修正の push 後に全体 CI を同時期の main と比べ直し、PR 固有の失敗0件（収集エラー・PostgreSQL を含む）を確認する。push したターンでは wait を報告しないこと。
