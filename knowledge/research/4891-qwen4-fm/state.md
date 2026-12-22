# 研究の現在地

- [研究 Issue #4891](https://github.com/Motoki0705/tennis-lab/issues/4891) の記録が正本。2026-12-22 の本人指示で固定条件 v2 の比較を事前登録した。進捗は [3D再構成の実験ボード](https://claude.ai/artifact/TpAHijmCKqwuMjYF3jAKtt) に示し、差があれば Issue の記録に合わせる。
- 実装は次まで commit 済み。作業場所は `issue-4891-qwen4-fm`、記録ブランチは `research/4891-qwen4-fm`、統合 draft PR は [#4893](https://github.com/Motoki0705/tennis-lab/pull/4893)。
  - A1: 入力表・教師
  - A2: トスのリリースの AI 提案
  - A3: 本人レビューの変換
  - B: 凍結 Qwen4 の特徴抽出
  - C: FM の学習・生成・評価・再生
- 教師は `match001-v1/teacher`（status reviewed、リリースは `match001-releases-v1`、75 区間）。
  - 本人のレビューは 2026-12-21 に完了: human_reviewed 68、human_annotated 7。
  - クリップ開始前のリリースは T007・T034。
  - フォールトした 1 本目のサーブのボールも教師に含めると本人が確認した。
- [E001](experiments/E001.md) の S1 の不一致は解釈 A（BF16 の丸めの差が深い層で増幅）と判定し、分割 prefill（chunk 1024）を採用した。
  - S2 を通過し、全 220 例の特徴 `m001-qwen4-v1` を抽出済み（LSF 4676、commit `50f153a`）。Drive への控えも検証済み（CPU ジョブ 4678）。
- [E002](experiments/E002.md) は本人の指示で 152,321 更新で中止（LSF 4683、run `20261221T195241Z-91fa`、`cancelled`）。15 万更新の checkpoint の Drive 公開は未確認。
- [E003](experiments/E003.md) の 6 条件を評価した。開発用 val の生成 seed 0 で、球は d（2.812 m）、骨盤は c（1.656 m）、MPJPE は f（129.8 mm）が最小。骨盤の d−c は +0.200 m [−0.013, +0.430]。学習 seed は 42 のみ。
- [E007](experiments/E007.md) の時系列損失で g は震えが減り主 3 指標が悪化した。h は d より骨盤加速度誤差が 90.66 mm/フレーム² 下がり、主 3 指標の点推定も悪化しなかった。[E008](experiments/E008.md) の FM は L と M の主 3 指標の差がいずれも未確定。
- [E009](experiments/E009.md) i〜l、h、L の FM は学習 LSF 4727・評価 4742 が完了。単眼骨格と校正を使う条件では、球は l（2.321 m）、骨盤と MPJPE は k（0.549 m・101.8 mm）が最小。足首を床に戻す幾何基準は骨盤 1.371 m。E003 と推論の入力条件が異なる。
- GPU 占有は LSF 4742 までで約 13.1/40 時間、残り約 26.9 時間（meiji-ia A100 80 GB 1 枚、同時 1 ジョブ、2027-01-04 まで）。以降のジョブは別途集計する。トスの AI 提案は 75 件で約 11.9 万トークン。
- サーバーの配置（`/hpc_share/$USER/` 起点）:
  - 環境は `qwen4-4891/`
  - 入力は `data/4891-match001-v1/`
  - 教師は `data/mono_scene_fm/match001-v1/teacher/`
  - 特徴はローカル XFS の `/var/tmp/$USER/mono_scene_fm_features/<版>/`

## 次の実験

- [E010](experiments/E010.md) で k に初期雑音の時間相関、l に時系列損失を加え、k の学習 seed 43 も比べる。E009 の骨盤誤差は i が 1.069 m、j が 1.409 m だったため、事前の規則で `e009m-fm` を選ぶ。
- E007 n は c と、選手だけを σ=2 で平滑した c と比べる。o の実行は n の結果で決める。E008 の L は diffusion も実行し、S・XL は事前の規則に従い FM を使う。[E004](experiments/E004.md) で学習 seed 43 の反復を含む Qwen の比較、[E005](experiments/E005.md) で映像エンコーダの比較を行う。E006 は予算が残れば行う。
- Qwen4 の学習 6 本（g を含む）は 3 並列で計 1.41 GPU 時間だった。大きな特徴は配置ごとに計時して残予算を見直す。予算を超えて進めない。
- 各 run の生成 seed 0 で同じ 3 例（`clip_045-cam0`・`clip_033-cam2`・`clip_024-cam1`）を使い、入力・教師・各手法の動画を同期してボードで比較する。

## 最終testの事前登録

[E002 の事前登録](experiments/E002.md#事前登録した評価)の最終 32 万更新の評価は未実施。以後の 3 万更新は val 曲線を見て決めたため、val は開発用の値とする。最終 test は開かない。
