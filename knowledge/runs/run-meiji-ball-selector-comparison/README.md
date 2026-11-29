# Meiji-4camのボール観測選択比較

[#2833](https://github.com/Motoki0705/tennis-lab/issues/2833) の固定入力による比較。

## 評価前の検証計画

- 4foldの除外cameraと固定分母は `test_fourfold_callback_and_geometry_are_invariant_to_heldout_evidence_and_labels` と `test_paired_bootstrap_resamples_whole_clips_with_their_support` を再利用する。run側では同じcameraの選択が全視点と全retained foldで一致し、Cの採否・座標・confidence・平滑化前座標が保存済みv4と一致することを全clipで照合する。
- 2D幅は小さな手計算入力で検証する。4・10・20 pxの厳密な境界、欠測・確認済み不在の分母とTPの変化、LOCO・gross error不変、同じ予測から得た候補上限を確認する。評価基盤の画像境界は `test_2d_scoring_uses_native_image_bounds_before_and_after_loess` を再利用する。
- 事前固定の検証は、Kペア共通設定、G8-contの一差分、val完了への束縛、選択commitと再起動ガードを確認する。短時間のCPUテストと、valの1 clip（各方式、全4view＋4fold）による入出力の試走を使う。固定testは選択commitの後に一度だけ開く。
