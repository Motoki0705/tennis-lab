# 子 Issue #3114: T2 追跡への GT の対応付け直しと自動連結

親は #2882（V6生成）。まず #3114 の本文と受入条件、#2882 の本文（全体方針・合意事項・構築方針）と最新コメントを読む。V6 の構成・規則・対象外はそこに従う。

## 前提と参照先

- 読むもの: `src/tennis_scene/multiview_tracking/README.md`、`src/tennis_scene/player_identity/`（README、`meiji_benchmark.py` の `_ground_truth` と `_identity_arrays`、`frozen_release.py`、`export.py`）、`src/tennis_scene/README.md` の「明治4カメラの選手同一性注釈版」、`knowledge/runs/run-i2746-cross-clip-player-id-ablation/`（GT の作り方、`gt_cross_clip.json`、自動連結の評価）、`knowledge/runs/run-i2749-multiview-tracking-ablation/`（T2 の再生成手順）、`src/tennis_scene/analytics/README.md` の同一性の契約。
- 固定値: `gt_cross_clip.json` の SHA-256 は `830ed2e0cbfccc9e77ac8c3b5dbbb399dcd5e8a4a810098034c1ffac37661ee8`。v5 は 275 行が accepted、1 行が mixed_track（clip_062 の P=0、[0,271) が player_04、[271,430) が player_02）。実データの v4・v5 は `data/tennis_multiview/processed/meiji_4cam/benchmarks/` 配下。
- 上流 store（メイン checkout の `.worktree-outputs/` 配下、データディスクへの symlink、読み取り専用）:
  - 3D 骨格候補: `parent-1739-issue-2444-primary/i2444/refine/timing/meiji4`
  - 観測 dataset（外観特徴 CLIP-ReID を含む）: `parent-2278-issue-2363-primary/i2363/i2363-all-v1/inputs/dataset/videos`
  - 旧追跡（v4/v5 の P 軸、対応付けの照合元）: `parent-1739-issue-2445-primary/i2445/integrated/meiji4`
  場所は引数で受け取り、Issue・PR・knowledge・コミットにローカルの絶対パスを書かない。
- 兄弟の子 #3113 がビルダーを作る。境界: このタスクは GT の対応付けと自動連結の計算と、それをビルダーへ渡す文書と API を担当する。`meiji_benchmark.py`・`build_meiji_event_benchmark.py` と #3113 が新設する v6 ビルダーのモジュールは編集しない。GT の対応付けの出力は、v5 のビルダーが読む `gt_cross_clip.json` と同じ構造を基本にし、紐付け先を v4 の manifest ではなく新しい追跡の digest に変えた新しい版の文書にする（P 軸の順、status・purity・混合区間を一般化した frame_intervals・reason）。根拠の監査記録は別ファイルにする。この形式を README に書き、#3113 が読めるようにする。
- GPU は使わない（新しい特徴抽出はしない）。T2 追跡の再生成と自動連結は CPU。長い処理は `tl parent-local-jobs start` で起動して `kind: "local"` で宣言する。

## 作業の区切り

1. 設計を読み、対応付けの規則（重なり・新しく結び付いた区間・複数の GT ID にまたがる場合・同じ GT ID の重複）とテストを先に決めて実装する。
2. T2 追跡を全69クリップで再生成し、対応付けを実行する。根拠が重なりだけで決まらない区間の量を集計する。目視確認が必要な量なら、#2746 と同じ独立4視点の手順（評価先の自動連結の結果を見ない）を使う。量が大きく確認しきれない場合は、集計と提案を添えて `needs_parent` で返す。
3. `match_default` の自動連結を新しい追跡で生成し、新しい GT と照合する。status 別件数・リンク精度・v5（#2746 の記録）からの変化の表と、一意に決まらないトラックの理由つき一覧、`mixed_track`・`unresolved` の件数の v5 との差を #3114 にコメントで記録する（#2748 の親の要望）。
4. ローカル検証と pre-commit を通して commit し、規約テストを実行してから push して ready PR を作る。番号・完全な HEAD・検証結果を報告して `state: "done"` を返す。

## 止めて親に返す場合

- 上流 store の欠落や、旧追跡と v4/v5 の P 軸の食い違い
- GT の対応が黙って受け継げない区間が多く、目視確認の量がこのタスクで扱えない場合
- #3113 の担当ファイルに手を入れる必要が出た場合
- 共有 `.venv` で `uv sync` を実行しない。v4/v5・上流 store・#2746 の GT を書き換えない。
