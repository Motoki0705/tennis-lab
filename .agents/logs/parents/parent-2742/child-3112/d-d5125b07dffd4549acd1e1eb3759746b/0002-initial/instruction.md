# 担当：子Issue #3112「身体配置の既定のsolver上限を200から800に切り替える」

人間が動画を確認して、既定の切替を了承済みです（2026-12-01、#2742 のコメント）。テスト付きの実装PRを、main向けのreadyで作ってください。

## 変更

- `src/tennis_scene/configs/pipeline.yaml` の `player_reconstruction.placement.max_nfev` を200から800にします。
  - 96行目の `max_nfev: 200` はコート校正の設定なので、触らないでください。
  - `window_max_nfev` は窓ごとの上限です。S1では使わないので、変えないでください。
- `src/tennis_scene/motion_alignment/temporal.py` の `TemporalPlacementConfig.max_nfev` のコード側の既定値（200）の扱いを決めてください。
  - 標準設定とコード側の既定値が食い違わない形にしてください。800にそろえる案、コード側の既定をなくして設定からの指定を必須にする案などがあります。影響する呼出元とテスト（`tests/benchmarks/coco17_placement.py`、`test_temporal.py`、`test_replay.py` など）を確認してから選び、理由をPR本文に書いてください。
  - 保存バッチの再生（`src/tennis_scene/evaluation/body_placement/replay.py`、`multiview_scene` の保存バッチ設定の読込）は、保存された値（200）を使い続けなければなりません。コード側の既定値の変更が、ここに静かに混入しないことを確かめてください。
- `src/tennis_scene/motion_alignment/README.md` など、既定を説明している箇所を更新してください。比較条件の表（S0–S3）の意味は変えないでください。

## テスト

- 標準のpipeline設定を読み込むと、`max_nfev` が800になり、他の配置設定が変わらないこと。
- 保存バッチのfixture（`tests/integration/tennis_scene/fixtures/multiview_saved_batch.yaml`、max_nfev 200）を読むと、200のまま使われること。
- 既存の配置・replay・設定のテストが通ること。

## 守ること

- 静かなフォールバックを入れないでください。
- 保存済み69本の再出力はしません。
- PR本文は日本語で書き、`Closes #3112` と `Refs #2742` を入れてください。
- push後のCI待ちは `kind: "ci"` で宣言してください。
