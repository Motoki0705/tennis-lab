#4437 の子 #4771 です。Issue 本文の目的・範囲・受入条件に加え、次の事情を渡します。

**親が確かめた仕組み**
- `src/tasks/ball_detection/data/dataset.py` の `_make_sample` では、`window.endpoints` が False の出自（Web・TrackNet・Meiji 3cam）は、まず `x·W_in/W′` で入力画素に写します。そのあと `_to_normalized_xy` が `(W_in−1)` で正規化します。
- そのため、保存画像の最終画素の中心より外側（`x > (W′−1)·…`）の観測点は、正規化した値が1を超えます。`src/utils/data/heatmaps.py` の `generate_gaussian_heatmaps` が、[0,1] の外の中心を0にします。それでも visibility は1のまま、損失に入ります。
- PR #4493 の作成セッションの報告では、既定の ConvNeXt 入力（512×288）で、Web 10点・TrackNet 6点がこれに当たります。数え直してください。
- Meiji 4cam は、#4630 の B1 で端点を端点に写す形にしました（`SelectedClip.endpoints`）。外部4件は、PR #4493 で同じ形にしています。
- 長系列の経路（`data/windows/`）に同じ問題があるかは、まだ確かめていません。

**PR #4493 と書き込みを分ける**
PR #4493（#4732、正式レビュー中）は、次のファイルを変更します。これらは編集しないでください。
- `src/tasks/ball_detection/` の README.md・configs/ball_source/*.yaml・configuration.py
- `data/`: README.md、datasets/README.md、`datasets/{__main__,contracts,external,observations,reader,rows,writer}.py`、selection.py、sequences.py、teacher.py、windows/plan.py
- dataset_statistics/README.md・dataset_statistics/inputs.py、evaluation/holdout_metrics.py
- generate_dataset/README.md・generation.py・sources/external/*
- visualization/README.md、`visualization/preview/{dataset,video}.py`、visualization/review/datasets.py
- テスト: tests/integration/tasks/ball_detection/test_external_windows.py、tests/support/tasks/ball_detection/external_sources.py、tests/unit/tasks/ball_detection/annotation/test_publication.py、tests/unit/tasks/ball_detection/data/datasets/test_dataset.py、tests/unit/tasks/ball_detection/data/test_datamodule.py、tests/unit/tasks/ball_detection/data/test_distribution.py、tests/unit/tasks/ball_detection/data/test_external_datasets.py、tests/unit/tasks/ball_detection/generate_dataset/test_external_sources.py

これらを変えないと直せない場合は、編集する前に `needs_parent` で報告してください。報告には、理由と最小の変更案を書いてください（特に長系列の windows/plan.py と、teacher.py・selection.py）。座標の規則を書いた README（data/README.md・data/datasets/README.md）の更新は、#4493 のマージ後に rebase してから行います。

**データ（読み取り専用。書き換えない・作り直さない）**
- `data/ball_detection/{web,tracknet,meiji}`（E: `[local path]`）
- digest は Web `ae40f4872de420b7e6c958183c5e5912b9beb5eb6b6232dead1bd5c388fd6a0a`、TrackNet `ee2d0302ce35d0d844a3971976c0a2be8bed9f0edb50a02c19fea8d0da12d9d1`、Meiji `d05b23362a95ee9e5f8fc18bd8a9822200820d1d5a9edd3a1c817b5fb55b3332` です。
- 実データの検証は、reader と教師の関数で行ってください。結果は worktree の outputs に置いてください。
- 座標の定義の根拠には、原本の注釈ツール（Web の注釈 UI・公開処理）、TrackNet の配布 CSV、Meiji 3cam の元 JSON、変換コードの該当箇所を使ってください。
- 学習は不要です。GPU を使う処理をする場合は、training queue を経由してください。

**進め方**
- 座標の定義によっては、正例を保全する写し方が複数考えられます。たとえば次のものです。
  - 端点の写し方に揃える
  - 最終画素の中心へ寄せる
  - 連続座標として −0.5 を補う
- 根拠に基づいて1つに決め、理由を報告に書いてください。想定外の座標（画像の外など）は、理由つきで止めてください。黙って外したり、不在にしたりしないでください。
- `src/utils` を変える場合は、下流の利用箇所を調べ、テストを加えてください。
- 全体 CI: main には ball_detection の外の既存の失敗があります（約208件。event_vlm の収集エラーを含む）。
  - PR と同時期の main を `gh workflow run CI --ref main -f shards=10 -f workers=2` で起動して比べ、PR 固有の失敗が0件であることを確かめてください。
  - push したターンでは wait を報告しないでください（HEAD が変わると blocker_repair_failed になります）。
- PR 本文は日本語で書いてください。「Closes #4771」を入れてください。

**報告**
コードとテストと検証が揃ったら、PR を作って `needs_parent` で報告してください。#4493 のマージ後の rebase と README の更新が残るためです。報告には次のものを入れてください。
1. 座標の定義と根拠の表
2. 選んだ写し方と理由
3. 実データの該当点の修正前後の表（clip・frame・保存座標、heatmap の最大値・ピーク位置、長系列の座標）
4. ほかのデータへの影響の表（出自・経路・split ごとに、変わる点の件数と変化量）
5. 境界テストの一覧（修正前に落ちることも含む）
6. PR の変更ファイルが、#4493 の一覧と重ならないことの確認
7. CI の比較
