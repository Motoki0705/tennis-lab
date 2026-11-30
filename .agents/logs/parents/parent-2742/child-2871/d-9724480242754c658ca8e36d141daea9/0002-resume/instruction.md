親（#2742）からの修正依頼です。PR #2874 の knowledge CI 失敗を直してください。

## 状況

- 診断記録 PR #2829 はmainにマージされました（merge commit `d648f56c9`）。その後、node番号の重複を直す PR #2890（merge commit `e0c982f26`）で、診断のnodeは `knowledge/nodes/tennis_scene/000113-run-meiji-body-placement-diagnosis.md` に移っています。
- `knowledge/runs/run-meiji-heading-reference/repro.sh` は、未マージだった `b37dbe3e` から `git archive` で診断bundleを取り出し、`PYTHONPATH=$repo:$study` で読み込んでいます。そのため、knowledge CIの `kg_repro_paths.py` を通りません。

## 依頼

1. 最新の `origin/main` をこのbranchに取り込む（mergeでよい。rebaseやforce pushはしない）。
2. `repro.sh` から `git archive` と一時展開をやめ、mainにある `knowledge/runs/run-meiji-body-placement-diagnosis/` を直接参照するようにする。repo外のパスや一時展開したパスを、`PYTHONPATH` やscriptの参照に入れない。`kg_repro_paths.py` が検証できる形にする。
3. 記録のREADME・証拠ファイル・PR本文で、診断bundleの参照先を、マージ済みのmain上のパス（必要ならcommit `d648f56c9` 以降）に直す。採点mask固定commit `08bff9311183555ade7423b68dea5984672f63fe` と、比較の結果を見ずに固定したという主張は変えない。
4. 変更後に `repro.sh` の検証モードを実際に実行して通ることを確かめる。加えて、`kg_validate.py --check-summary --base-ref origin/main`、`kg_repro_paths.py`、関連pytest（`tests/unit/tennis_scene/evaluation/body_placement/` と `tests/unit/tennis_scene/pipeline/test_trace_player_placement.py`）、pre-commitを通す。
5. pushして、PRのCIが全部通るまで確認する。

## 守ること

- このPRがknowledge nodeを追加する場合、番号はmainの `tennis_scene/.sequence` の最大値+1にする。現在のmainでは113が予約済み。#2743 の #2865 が114を使う予定なので、衝突しそうならPR本文に明記する。
- 採点maskの値・列名・理由コードは変えない。変える必要が出たら、変えずに理由を報告する。
- マージはしない。正式レビューの依頼は親が行う。
- 終わったら、HEAD、CIの各checkの結果、実行した検証コマンドと結果を報告する。
