# #3403 の具体指示: 採用した E014（G90F45）の身体配置の変更を main に取り込む

研究issue #3277（Tennis Scene の向きの急変と短い消失）の「取り込み」の子 #3403。担当は `primary`。Issue 本文の受入条件を満たす通常PRを作る。

## 背景
- #3277 の最終test（事前登録 commit `98187680048e4ab98b3ede6ba7e6b50c6e5f81ca`、test 11 clip で1回）で、E014 の G90F45（候補commit `dded860a3caec44aceab5609a3c1347e408f3de3`）が採否規則を満たした（`eligible=true`。mesh可用率 +0.422 pp、消失区間 57→24、向きと副指標は非劣性）。
- 候補commitは、評価commit `9bdf7f649946b5942475cb6eb52db7cb39ac7c28`（#3317 の merge）の上に、研究記録の commit と、E002/E005（単一外れ視点の除外）・E007（GVHMR 境界保持）・E008（統合）・E014（局所的な配置し直し）の commit を積んだもの。
- `9bdf7f64` 以降、main ではこれらのファイル（`src/tennis_scene/motion_alignment/`、`src/tennis_scene/pipeline/components/body/`、`multiview_scene/recipe.py`、`pipeline/recipes/assets.py`）は変わっていない（親が `git log 9bdf7f64..origin/main` で確認）。
- 研究記録（読むだけ）: 記録branch `codex/research-meiji-player-gap-heading` の `knowledge/research/meiji-player-gap-heading/`（`experiments/E005.md`・`E007.md`・`E008.md`・`E014.md`・`E015.md`、`state.md`）。worktree は `[local path]`。

## やること
1. **コードの取り込み**: `git diff 9bdf7f649946b5942475cb6eb52db7cb39ac7c28 dded860a3caec44aceab5609a3c1347e408f3de3 -- . ':!knowledge'`（12ファイル）を、この worktree（最新の main から作った branch `codex/parent-3277-issue-3403-primary`）に入れる。研究記録（`knowledge/`）は入れない。
   - 実験の途中の commit 履歴は残さなくてよい。変更の意味ごとに整理した commit にする（例: 単一外れ視点の除外、GVHMR 境界保持、局所的な配置し直し、本番設定）。
   - 取り込んだ後の差分を読み、実験用の名前・コメント・不要な分岐が残っていないか確かめる。**挙動は変えない**（下の照合で確かめる）。直したい点があれば、挙動を変えずに直せるものだけ直し、PR本文に書く。
2. **本番の配置設定**: パイプラインの既定値を決める設定（`src/tennis_scene/configs/pipeline.yaml` の身体配置の節。ほかに既定値を持つ場所があればそこも）で、次の8項目を有効にする。
   `exclude_single_outlier_view: true`、`outlier_view_heading_window_frames: 8`、`outlier_view_heading_max_deg: 45`、`gvhmr_boundary_hold: fixed_endpoint`、`gvhmr_flip_refit_seed_deg: 90`、`gvhmr_flip_refit_grow_deg: 90`、`gvhmr_flip_refit_max_deg: 45`、`gvhmr_flip_refit_sigma_deg: 10`
   - 設定の読み込み（Hydra/dataclass）と記録される配置設定（`recorded_settings()`）に8項目が入ることをテストで確かめる。
   - 設定を読む既存の経路（`multiview_scene`、`meiji_v6` の再構成・公開、評価の再生など）が壊れないことを、関連 pytest で確かめる。評価の再生（`evaluation/body_placement`）は公開物の設定を復元するので、本番設定を変えても基準の再生は変わらないはず。変わるなら止めて報告する。
3. **E015 の指摘の修正**: 局所的な配置し直しを有効にすると、`reconstruction.py` で `trace_sink` に渡す snapshot が置き換え前の状態になり、`StageRecorder.finish`（`src/tennis_scene/evaluation/body_placement/stages.py`）の `final_root_body_to_court` と、そこから求める物理 heading・時間微分が置き換え前の回転になる（`renderer_root_body_to_court` は置き換え後）。
   - 段階の記録が置き換え後の回転と一致するように直す。ただし**評価の採点の CLI と採点の値は変えない**（採点は組立後の renderer の回転を使っている。評価コードは #3277 で固定されている）。直し方が評価コード（`src/tennis_scene/evaluation/body_placement/` の比較CLI・採点）の変更を必要とするなら、変更せずに止めて報告する。`stages.py` が評価の採点に関わるかどうかも確かめて報告する。
   - 置き換えが起きる合成ケースで、記録の最終回転・物理 heading が組立後の mesh と一致するテストを加える。
4. **README**: 新しい設定と処理を、該当するREADME（`src/tennis_scene/motion_alignment/README.md`、身体配置の README など）に簡潔に書く。二重管理しない。
5. **照合（受入条件）**: 取り込んだ HEAD（clean）で、評価の CLI（`python -m src.tennis_scene.evaluation.body_placement`）を使い、validation 11 clip で次を行う。**test は使わない。**
   - 候補の再生: `--placement-overrides` に上の8項目の JSON。
   - 基準の再生: override なし。
   - reference は作らなくてよい（作る場合は評価commitの値と照合する）。
   - NPZ の SHA-256 を、E015 の receipt と照合する: 候補は `[local path]`、基準は同じディレクトリの `baseline/receipt.json`。11本ずつ一致すること。一致しなければ原因を調べて報告する。
   - データ: `[local path]`（symlink を解決した絶対パスを渡す）、SMPL 資産 `[local path]`。CPU のみ（`CUDA_VISIBLE_DEVICES=`、スレッド2）。実行は `tl parent-local-jobs start` で行う。
   - E015 の実行スクリプト（`.../outputs/e015/validation.D08gk3/reproduce.sh`・`commands.log`）を参考にしてよい。
6. **テストと PR**:
   - 関連 pytest（身体配置・motion_alignment・パイプライン設定・評価の再生）と pre-commit を通す。共通指示の規約テストも実行する。
   - PR本文は日本語。`Closes #3403`、`Refs #3277`。受入条件ごとに証拠（照合の結果と出力の所在、pytest の件数と結果、変更したファイルの要約）を書く。研究上の根拠は記録branchの `experiments/E014.md`（最終test の節）と `E015.md` を参照する。
   - ready PR の番号・完全な HEAD・検証結果を報告して、PR の CI 完了前に `state: "done"` を返す。

## 守ること
- 評価コード（`src/tennis_scene/evaluation/body_placement/` の比較CLI・採点）・幾何参照・D0 評価manifest・v6 の選手GTは変えない。
- 公開済みの multiview-v6 は再生成しない。GPU は使わない。
- 研究記録（`knowledge/research/`）は書かない。
- 迷ったら、挙動を変えない方を選び、判断と理由を報告する。
