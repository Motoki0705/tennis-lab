# 担当issue &#35;3785

結果 → 親の判断と理由 → 実際の行動 → 次の結果を、参照で辿る表示です。

反映範囲: このHEADの記録集合 4 件。記録時刻 2026-12-08T05:13:33.328403+00:00 〜 2026-12-08T05:15:30.127968+00:00。

公開待ち: このHEADのmain反映と、まだGitに無い非公開記録は `decision-log-status` で照合してください。ここでは未公開件数や最新状態を推測しません。

[上の階層](../README.md) · [親一覧](../../README.md)

4 記録 / 判断 1 件。失敗・拒否の結果: 0 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。

## 最近の親判断

判断 1 件。直近1件を表示。過去の判断は各活動の詳細へ。

| 時刻・対象 | 結果 | 親の判断と理由 | 次の行動・実行状態 | 根拠 |
| --- | --- | --- | --- | --- |
| [判断 454](../activity-5c423d95b04d44b889c17b571971be65/README.md#record-bcb58972b5b54886a5ff09401564ec91)<br>2026-12-08T05:13:33.328403+00:00（記録時刻）<br>[親 &#35;3780](../README.md) / [担当 &#35;3785](README.md) | 入力: 初回要求・合意（根拠参照） | continue: &#35; 親からの補足（&#35;3785）<br><br>&#35;&#35; 確定している状態<br><br>- &#35;3782・&#35;3783・&#35;3784 はマージ済み。analytics と Web の取り込み、再構成の保存先は &#96;data/tennis&#95;multiview/matches/match&#95;001&#96; を読む。&#96;match&#95;001&#96; は36,599ファイルで、&#96;manifest.json&#96; と &#96;SHA256SUMS&#96; の検証が通る。<br>- 旧配置（&#96;data/tennis&#95;multiview/raw/&#96;・&#96;processed/&#96;、保管ディスク側の同じツリー）は、これまでの子で変更していない。<br>- 親 &#35;3714 の test 採点は完了し、旧配置の最新公開版を残す理由は無くなった。最新公開版も他の旧版と同じ削除候補として扱う。<br>- 名前が &#96;tennis-lab-3714&#96; で始まるコンテナとボリュームは親 &#35;3714 が管理する。一覧にも含めない。<br><br>&#35;&#35; 親が読み取りだけで測った容量（下調べ。正式な一覧では測り直す）<br><br>保管ディスク側の &#96;data/tennis&#95;multiview/&#96;:<br><br>- 旧公開版: v1 47GB、v2 3GB、v3・v4・v5 各14GB、最新公開版 70GB、選手ID連結 3.7MB、選手評価用の固定データ 0.2GB。<br>- 途中生成物の隠しディレクトリ4つ: 各14GB。<br>- 明治3カメラ: RAW 66GB、処理済み 6.6GB、ほかにtar。<br>- 単眼サンプル: RAWと処理済みで約0.3GB。<br>- 明治4カメラのRAW 32GB、処理済みの &#96;dataset&#96; 2.9GB。<br>- &#96;matches/&#96; 35GB（保管処理が新配置の一部を写したもの。新配置の保管の扱いは設定とあわせて決める）。<br><br>作業ディスク側: 旧配置の &#96;raw/&#96; 32GB（&#96;match&#95;001/raw&#96; と実体を共有しているかを確認する）、&#96;processed/&#96; 4.1GB（注釈の旧版、終了原因の下書き・旧版・レビュー用素材など）。<br><br>&#35;&#35; 進め方と制約<br><br>- &#42;&#42;削除・移動は実行しない。&#42;&#42; 一覧と、対象を列挙するdry-runのコマンド、実行用のコマンドを用意する。実行は親が人間の確認を得てから行う。<br>- 一覧は対象ごとに、リポジトリ相対のパス（保管ディスク側は保管ツリー内の相対パス）、容量、ファイル数、扱い（削除・移設・据え置き）、現行コードから参照が無い根拠を示す。<br>- &#42;&#42;実体の共有を確かめる。&#42;&#42; 旧配置と &#96;match&#95;001&#96; がハードリンクで実体を共有している範囲を、inodeで確かめる。削除で実際に空く容量（共有分を除く）を、見かけの容量と分けて示す。削除後に &#96;match&#95;manifest verify&#96; が通ることを確かめる手順を付ける。<br>- &#42;&#42;人が作ったものを消さない。&#42;&#42; 旧配置にある人の作業（同期、クリップ区間、スコア、終了原因のレビュー、目視の参照ラベルなど）が、&#96;match&#95;001&#96; の &#96;human&#95;annotation/&#96;・&#96;evaluation/&#96; にすべて移っていることを対象ごとに示す。移っていないものが1つでもあれば、削除候補にせず &#96;needs&#95;parent&#96; で返す。<br>- &#42;&#42;旧配置を読むコードが残っている箇所を一覧にする。&#42;&#42; 親…（表示省略・記録本文を参照） | parent.delegate（新しいAIの起動 / 実行中） [行動 455](../activity-5c423d95b04d44b889c17b571971be65/README.md#record-6aa5a9631ff94c1da6394029f8d7f087) → [行動 456](../activity-5c423d95b04d44b889c17b571971be65/README.md#record-2319f3d00b774fdc86df98f38b8fd01d)<br>実行の結果: [結果 457](../activity-5c423d95b04d44b889c17b571971be65/README.md#record-6cb5bb38b28646f7a521afe687e0f812) unknown / machine: runner.result: agent started / completion and task acceptance unknown | [記録本文](../activity-5c423d95b04d44b889c17b571971be65/event-bcb58972b5b54886a5ff09401564ec91.json)<br>[根拠](https://github.com/Motoki0705/tennis-lab/issues/3785)（内容識別あり・全文復元は未保証）<br>根拠非公開・記録不足: capture&#95;source=parent.delegate; artifact=operation judgement; content&#95;sha256=105840a545b59d5e5abe284b1d10a3d96e87e1c9f01380af092c0d6ebf888ba4; private evidence<br>次の記録: [行動 455](../activity-5c423d95b04d44b889c17b571971be65/README.md#record-6aa5a9631ff94c1da6394029f8d7f087)、[行動 456](../activity-5c423d95b04d44b889c17b571971be65/README.md#record-2319f3d00b774fdc86df98f38b8fd01d) |

直近の観測（受入の判定とは別）: [結果 457](../activity-5c423d95b04d44b889c17b571971be65/README.md#record-6cb5bb38b28646f7a521afe687e0f812) unknown / machine: runner.result: agent started / completion and task acceptance unknown<br>[行動 456](../activity-5c423d95b04d44b889c17b571971be65/README.md#record-2319f3d00b774fdc86df98f38b8fd01d) 新しいAIの起動 / 実行中

## 活動別の結果と判断

| 対象・期間 | 件数と未確認 | 最新の記録 |
| --- | --- | --- |
| [parent.delegate・runner.result / 担当issue &#35;3785 / https://github.com/Motoki0705/tennis-lab/issues/3785](../activity-5c423d95b04d44b889c17b571971be65/README.md)<br>2026-12-08T05:13:33.328403+00:00 〜 2026-12-08T05:15:30.127968+00:00 | 4 記録 / 判断 1 件。失敗・拒否の結果: 0 件。未判断の結果: 1 件。親の確認未記録: 1 件。判断済み未実行の計画: 0 件。記録不足の最終報告: 0 件（結果イベント単位）。最終報告の観測対象外: 1 件（結果イベント単位）。<br>公開workerログ: 0 ターン（分母）。対応イベントあり: 0 ターン / 対応イベントなし: 0 ターン。イベントのみ: 0 ターン。和集合: 0 ターン。最終報告なし（終了・欠落の根拠あり）: 0 ターン。稼働中: 0 ターン。終了未確認: 0 ターン。最終報告あり・公開保留: 0 ターン。 | [結果 457](../activity-5c423d95b04d44b889c17b571971be65/README.md#record-6cb5bb38b28646f7a521afe687e0f812) unknown / machine: runner.result: agent started / completion and task acceptance unknown<br>[行動 456](../activity-5c423d95b04d44b889c17b571971be65/README.md#record-2319f3d00b774fdc86df98f38b8fd01d) 新しいAIの起動 / 実行中 |

