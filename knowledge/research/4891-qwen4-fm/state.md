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
- [組 3](experiments/E004.md#観測) の 7 本は LSF 4747 で学習、4753 で評価を完了。Qwen4 の骨盤誤差の学習 seed 43−42 は FM +0.066 m、diffusion +0.097 m。クリップ単位の区間は学習 seed 間のばらつきを含まない。
- [E007](experiments/E007.md) の h は d より骨盤加速度誤差が 90.7 mm/フレーム² 下がり、主 3 指標の点推定も悪化しなかった。n は c より骨盤誤差が 0.136 m 増えた。事前の規則で選手だけの後処理（σ=2）を採用し、o は実行しない。
- [E008](experiments/E008.md) の FM は骨盤が M、MPJPE が XL（125.3 mm）で最小。両方式とも L−M の主 3 指標の差は未確定。
- [E009](experiments/E009.md) は E003 と推論の入力条件が異なる。単眼骨格と校正を使う i〜m のうち、球は l（2.321 m）、骨盤と MPJPE は k（0.549 m・101.8 mm）が最小。m−i の骨盤は −0.066 m [−0.151, +0.030]。球と MPJPE は映像特徴を使う i の方が良い。
- [E010](experiments/E010.md#観測) の 4 本は LSF 4754・4755 で学習、4756 で評価を完了。
  - a は位置・姿勢・震えが悪化し不採用。b は l より骨盤加速度誤差が 226.1 mm/フレーム² 下がり、骨盤位置と MPJPE も改善した。骨盤誤差は k より 0.184 m 大きい。
  - c で k の骨盤の改善を再現した。学習 seed 43−42 の差は骨盤 +0.029 m、球 +0.236 m。球の小さな差で優劣を決めない。
  - 骨格・校正・再入力を使い映像特徴だけを外した d は、k との差が骨盤 −0.001 m [−0.064, +0.057]、MPJPE +7.6 mm [+6.4, +8.9]。主 3 指標のうち、この条件で Qwen4 特徴による改善を確認できたのは姿勢だけだった。
- [E005 の読み取り試験](experiments/E005.md#観測)が完了。元の格子・特徴だけの球の中央値は Qwen4 139.2 px、V-JEPA 30.7 px。順位の付け方は結果を見て決め、V-JEPA と DINOv3 を選んだ。3D への効果は未確認。
- GPU 占有は LSF 4763 までで約 18.7/40 時間、残り約 21.3 時間（smoke 4743〜4746 の計 813 秒を含む）。meiji-ia A100 80 GB 1 枚、同時 1 ジョブ、2027-01-04 まで。以降のジョブは別途集計する。トスの AI 提案は 75 件で約 11.9 万トークン。
- サーバーの配置（`/hpc_share/$USER/` 起点）:
  - 環境は `qwen4-4891/`
  - 入力は `data/4891-match001-v1/`
  - 教師は `data/mono_scene_fm/match001-v1/teacher/`
  - 特徴はローカル XFS の `/var/tmp/$USER/mono_scene_fm_features/<版>/`

## 次の実験

- [E004](experiments/E004.md) の Qwen3.5-4B の全例抽出を LSF 4764 に投入。次は V-JEPA を全例抽出し、4B と V-JEPA をそれぞれ 4 条件で学習する。
- V-JEPA は [E005](experiments/E005.md) の映像特徴だけの 2 条件に加え、読み取り試験後に [E011](experiments/E011.md) を登録。E009 k・E010 b の特徴だけを替え、骨格・校正と再入力を使うときに球の 3D 誤差が下がるか測る。
- 続いて E004 の Qwen3.8-27B、E005 の DINOv3 を測る。E006 は予算が残れば行う。
- 大きな特徴は配置ごとに計時して残予算を見直す。予算を超えて進めない。
- 各 run の生成 seed 0 で同じ 3 例（`clip_045-cam0`・`clip_033-cam2`・`clip_024-cam1`）を使い、入力・教師・各手法の動画を同期してボードで比較する。

## 最終testの事前登録

[E002 の事前登録](experiments/E002.md#事前登録した評価)の最終 32 万更新の評価は未実施。以後の 3 万更新は val 曲線を見て決めたため、val は開発用の値とする。最終 test は開かない。
