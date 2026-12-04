# #3403 親の判断（2点）

## 1. `PlacementClip.config()` の互換処理 → **加えない**
- 公開物に無い設定項目を無効値で黙って補うのは、静かなフォールバックになる。`replay.py` の「公開物に無い項目は明示の override を求める」は #3277 で固定した評価コードの意図した設計なので、変えない。
- 親の指示が誤っていた（基準を「override なし」で再生させた）。#3403 の受入条件を訂正した。
- **基準の再生**は、新設8項目を `TemporalPlacementConfig` の既定値（無効）で明示した override で行う:

  ```json
  {"exclude_single_outlier_view": false, "outlier_view_heading_window_frames": null, "outlier_view_heading_max_deg": null, "gvhmr_boundary_hold": false, "gvhmr_flip_refit_seed_deg": null, "gvhmr_flip_refit_grow_deg": null, "gvhmr_flip_refit_max_deg": null, "gvhmr_flip_refit_sigma_deg": null}
  ```

  この出力の NPZ を E015 の `baseline/receipt.json` と11本ずつ SHA-256 で照合する。無効にすれば従来と同じ動作になることの確認になる。
- 候補の再生（G90F45 の8項目）も、最終 HEAD で E015 の `candidate/receipt.json` と照合し直す（`337d4f9b` 以降に `reconstruction.py` を変えたため）。
- PR本文に、公開済み v6（新設8項目が無い）を再生するには明示の override が要ることを書く。

## 2. `StageRecorder.finish()` の保持フレーム → **同じ PR で直してよい**
- `stages.py` は評価のモジュールにあるが、`StageRecorder` は診断用で、採点（`v6.py`）は `stages.py` から `renderer_rotation` だけを使う。**`renderer_rotation` とそれが使う処理は変えない。**
- 直し方は明示的にする。GVHMR 保存区間の外の保持フレームを、どう扱うか（例: 配置後の回転で角運動を計算する、または理由付きで無効として返す）をコードとテストで一意に決め、黙って値を捨てたり埋めたりしない。選んだ扱いと理由を PR本文に書く。
- 実データでも起きるかを確かめる: 最終 HEAD で、validation 11 clip の候補の再生に `StageRecorder` を付けて `finish` まで通す（E015 の診断付き再生 `diagnostic.RcUKpK` を参考にしてよい。所在は `[local path]`）。例外が出ないことと、置き換えた区間で記録の最終回転が `renderer_rotation` と一致することを報告する。
- **採点が変わらないことの確認**: 最終 HEAD で、E015 の reference・baseline・candidate の bundle（`[local path]` の下）に対して `score --split val` を実行し、E015 の `report.json` とディレクトリの項目以外が一致することを確かめる。

## 続き
上の照合・規約テスト一式・pre-commit を通して push し、ready PR を作る（`Closes #3403`、`Refs #3277`）。ready PR の番号・完全な HEAD・検証結果を報告して、PR の CI 完了前に `state: "done"` を返す。
