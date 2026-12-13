PR #4630 は main にマージされました（merge commit 6bb0dd338612c979f14afaf99161e764dcde3321、PR head b5bfb7855）。正式レビューの blocker B1〜B6 の修正は、同値検査と短い学習（c60a417fb）の後に入っています。旧 store reader は最後の子が削除するため、同値検査を実行できるのは今だけです。マージ後の成果で元の受入条件を確かめます。

依頼（main 6bb0dd338 またはそれ以降で実行。コードの変更は不要で、欠陥を見つけたら修正の前に報告すること）:
1. 実データの同値検査を、#4630 と同じ3段階（facts、pixels、augmentation）で 1,300 clip と 1,800 clip について再実行し、差分0であることを確認する。比較基準は前回と同じ旧コード（00f77c889）とする。CPU の長時間 job は共有 queue か local job で実行する。
2. 長系列 DPT と ConvNeXt の短い学習を、前回と同じ設定で training queue から再実行し、完走と、実験記録（digest・clip/split の一覧・解決済み設定・seed・commit）の一致を確認する。knowledge への新しい記録や PR は不要。結果は #4569 にコメントで記録する。
3. Meiji 4cam を含む設定で窓を組み立て、B1 の境界の正例（前回の8点）が非ゼロの heatmap になることを確認する。

待つときは wait で報告してよい（push はしないこと）。
