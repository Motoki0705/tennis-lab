# #2855 ターン8: 正式レビュー major への対処（PR #3125 を src 無変更にする）

## 背景
PR #3125（HEAD a60f9fb52fbcf2072d64d6f9103ca566b5c869f5）の正式レビュー（run parent-2743-2875925901114982b92832ef0498109c、round 1）が major を返した。

> E6の追加で準備済みのV6ストアを再利用できなくなる。`player_motion_refinement/__main__.py` のE6追加だけを差し替えると、標準パイプラインと #3113 のV6ビルダーで実装ハッシュが変わる。標準パイプラインは `orchestrator.py:98` の全 `src` ハッシュをコンポーネントのキャッシュキーに使い、V6の `reconstruction.py`（`body_source_files`）は比較CLIをハッシュ対象に含めている。V6を同じ `--work` で `prepare` から `precompute` や `place` へ進めると、既存ストアの照合で停止する。

## 親の判断
- 問題は採用する。ただし、レビューが提案した「標準パイプラインと V6 のキー計算から比較 CLI を除外する」修正は行わない。キー計算は #2882（別の親の担当）と標準 pipeline の領域で、#2743 の範囲外。
- 人間の方針（#2743 の https://github.com/Motoki0705/tennis-lab/issues/2743#issuecomment-7303330909、#2882 の https://github.com/Motoki0705/tennis-lab/issues/2882#issuecomment-7303331624）では、後段補正は不採用で V6 の経路に入れない。E6 を main の CLI に公開する必要はない。再現は既に歴史的 checkout `4004ac4a` で行う設計になっている。
- したがって、本 PR は `src/` と `tests/` を main から変えない knowledge 記録だけの PR にする。

## やること
1. `git revert --no-edit dc1e2454fec9629a00b2222a51b51e19ec576d6c` で E6 の CLI 公開（`src/tennis_scene/player_motion_refinement/README.md`、`__main__.py`、`tests/e2e/tennis_scene/test_player_motion_refinement_cli.py`）を打ち消す commit を追加する。履歴の書き換え（rebase・force push）はしない。`dc1e2454` と `4004ac4a` は merge 後も main の履歴から到達できるようにする。
2. `git fetch origin main` し、main が進んでいれば取り込む。node 番号が main の `.sequence` 以下になったら振り直す。
3. `git diff --name-only origin/main...HEAD` が `knowledge/` 配下だけであること、`git diff origin/main...HEAD -- src tests` が空であることを確認する。加えて、main の作業ツリーと本 branch の作業ツリーで `src` 集合 SHA-256（`source_digests(PROJECT_ROOT / "src")` を `document_digest` したもの等）が一致することを確かめ、値を記録する。
4. knowledge 記録（`knowledge/runs/run-meiji-player-motion-ablation/README.md`・`repro.md`、node 166、必要なら `knowledge/summary.md`）を直す。
   - E6 の CLI 公開は実験 branch の commit `dc1e2454`（`4004ac4a` に含まれる）だけにあり、merge 前に打ち消して main の `src` を変えていないこと、理由（標準 pipeline と V6 ビルダーのキャッシュキーを保つため）を一文で書く。
   - E6 の再現は歴史的 checkout から行うと明記する。main の CLI で `--config E6` が使えると読める記述を残さない。
   - 「比較CLIを保存した」は「E0〜E5 の比較 CLI は main にある」等、事実どおりに直す。
   - `evidence-sha256.txt` などのハッシュ目録が対象ファイルを含むなら更新し、knowledge 検証を通す。
5. PR #3125 のタイトルと本文を直す。タイトル例: 「人物時系列補正（#2743）の不採用と評価記録を knowledge に残す」。本文に `Closes #2855`、`Refs #2743` を残し、「E6 を比較 CLI に公開」の記述を消す。正式レビューの major とこの対処（revert、src/tests の差分 0、src 集合 SHA-256 の一致）を書く。実行証拠の JSON は新 HEAD で更新する。
6. push 前の規約テスト（`.venv/bin/python -m scripts.ci_metrics.prepush`）をローカルジョブで実行し、通ったら push する。CI の完了は待たずに done で返す。

## 返す内容
新 HEAD、revert commit、`origin/main...HEAD` の変更パス一覧、`src` 集合 SHA-256 の照合値、knowledge 検証と prepush の結果、PR タイトル・本文の更新内容。
