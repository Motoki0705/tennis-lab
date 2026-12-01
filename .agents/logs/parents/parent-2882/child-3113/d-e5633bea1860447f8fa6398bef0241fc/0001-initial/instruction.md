# 子 Issue #3113: multiview-v6 のビルダーとパイロット

親は #2882（V6生成）。まず #3113 の本文と受入条件、#2882 の本文（全体方針・合意事項・構築方針）と最新コメントを読む。V6 の構成・規則・対象外はそこに従う。

## 前提と参照先

- 設計の出発点: v5 のビルダー `src/tennis_scene/player_identity/meiji_benchmark.py` と `src/tennis_scene/scripts/build_meiji_event_benchmark.py`、`src/tennis_scene/README.md` の「明治4カメラの選手同一性注釈版」、`src/tennis_scene/multiview_tracking/README.md`、`src/tennis_scene/multiview_scene/README.md`、`knowledge/runs/run-i2749-multiview-tracking-ablation/`（T2 と身体下流の再計算の手順と実測）、`knowledge/runs/run-meiji-multiview-scene/`（69クリップの身体経路の実測）。実装前に読み直し、v5 の仕組み（固定 SHA-256、ハードリンクの staging、原子的 rename、verify mode、v4 の samefile 検査）をどこまで再利用・一般化するか決める。
- 固定値: v5 の manifest.json の SHA-256 は `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7`、SHA256SUMS は `d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b`。実データの v5 は `data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5`。
- 上流 store（メイン checkout の `.worktree-outputs/` 配下、データディスクへの symlink）:
  - 3D 骨格候補: `parent-1739-issue-2444-primary/i2444/refine/timing/meiji4`
  - 観測 dataset（校正・alignment・ボール・person detection・ViTPose・DINO・外観特徴）: `parent-2278-issue-2363-primary/i2363/i2363-all-v1/inputs/dataset/videos`
  - バッチ記録: `parent-2278-issue-2363-primary/i2363/i2363-all-v1/all/progress/d1df39596d4f47f1896cb535191e7040/progress.json`
  - 旧追跡（v1/v5 の ID、拒否検査の材料）: `parent-1739-issue-2445-primary/i2445/integrated/meiji4`
  これらは読み取り専用。場所は引数で受け取り、Issue・PR・knowledge・コミットにローカルの絶対パスを書かない。
- 配置プロファイル: #2742 は S1 を採用し（#3001 マージ済み）、V6 に渡す設定は `player_reconstruction.placement` の `max_nfev: 800`、他は `src/tennis_scene/configs/pipeline.yaml` の今の既定。ただし #2742 の V6 向けの結論は、既定の切替（#3112）のマージと、#2742 が行う T2×S1 の組合せ確認の合格がそろった時点で確定する。それまでは確定済みプロファイルの一覧を空にし、公開先への本生成は拒否する。#2742 の担当ファイル（`temporal.py`・`mesh_placement.py`・`pipeline.yaml`）と `motion_alignment/configuration.py` の `PLACEMENT_SCHEMA` の定義は変更しない（検証に使うだけ）。
- 選手同一性: 兄弟の子 #3114 が、T2 追跡の P 軸に対する GT の文書（v5 のビルダーが読む `gt_cross_clip.json` と同じ構造を基本に、紐付け先を新しい追跡の digest にした新しい版）と、`match_default` の自動連結文書を作る。このタスクでは、その GT 文書を受け取り、紐付け先の digest と追跡の一致を検証してから scene の identity 配列（`source=annotation`）に入れる口を作り、合成した文書でテストする。`src/tennis_scene/player_identity/frozen_release.py` と #3114 が新設するモジュールは編集しない。パイロットの scene には identity を入れず、manifest に「未結合」と明記する（黙って空にしない）。
- 自動連結サイドカーは公開版の manifest SHA-256 に結び付き、公開版とは別のディレクトリに置く（#2748 の親との合意）。置き場所の候補を設計し、PR で示す。

## 作業の区切り

1. 設計を読み直して実装し、テストを書く。ローカル検証と pre-commit を通して commit し、draft PR を作って push する。
2. パイロット: clip_013・clip_014・clip_062 を含む3〜5クリップで、固定入力の照合 → T2 追跡 → multiview_scene prepare → run（GPU）→ イベント再生成 → 組立と再検証まで通す。GPU の段は必ず共有 training queue に worktree の cwd から投入する（`TRAINING_QUEUE_DIR` はメイン checkout の `.training_queue`、手順は training-queue skill）。queue の worker を起動・serve しない。出力は作業 store（worktree の出力先）に置き、公開先 `multiview-v6` には書かない。投入したら job ID を `kind: "queue"` で宣言して終了する。CPU の長い処理は `tl parent-local-jobs start` で起動し `kind: "local"` で宣言する。
3. 結果を受け取ったら、段階別の CPU/GPU 時間・VRAM ピーク・RSS と、全69クリップの GPU 時間の見積もりを #3113 にコメントで記録する。来歴検証・ボールのバイト一致・イベントの一致・v4/v5 不変の照合結果も残す。
   あわせて、#2742 の T2×S1 の組合せ確認が読み取り専用で使えるよう、パイロットの T2 追跡・身体入力（body_view_selection・HMR2）・GVHMR の store の来歴目録（commit、設定、SHA-256 の目録、対象 clip、作業 store 内の相対的な置き場所）をファイルにまとめ、最終メッセージでその場所を親に伝える。親が #2742 の親へ渡す。
4. GVHMR の先行計算（人間の承認済み）: パイロットで経路が通ったら、全69クリップについて同じ経路を候補プロファイルで作業 store に計算する（公開先には書かない）。目的は body_view_selection・HMR2・GVHMR のキャッシュを、段階B（#2742 の確定後に main の commit で再実行）で再利用できるようにすること。キャッシュの実行キーがこの PR の未マージ変更に依存しないかを確かめ、依存するなら投入前に親へ返す。投入したら job ID を宣言して終了する。
5. 結果を受け取ったら、全69クリップ分について 3 と同じ来歴目録を作る。
6. PR を ready にして、番号・完全な HEAD・規約テストを含む検証結果を報告して `state: "done"` を返す。

## 止めて親に返す場合

- 上流 store と v5 の pins の不一致、欠落、来歴の食い違い（黙って作り直さない）
- イベントやボールが v5 と一致しない場合（件数と理由を付ける）
- 実行キーや設計の都合で、#3114 との境界や #2742 の担当ファイルに手を入れる必要が出た場合
- 共有 `.venv` で `uv sync` を実行しない。v4/v5 と上流 store を書き換えない。
