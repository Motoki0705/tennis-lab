# PR #3404 正式レビュー1回目の major 3件 → 3件とも採用。修正してください

レビュー対象 HEAD は `fcaf92e5607447d0c7a7f997612985e9c4a96c4b`。指摘の原文は `tl parent --parent 3277 merge-status --run-id parent-3277-a9fa840079a04303ac6fa9b81de625c7` の `review.result.major`。

## 1. 局所再配置を採用した成果物で、Blender 書き出しと候補ランキングが止まる（最重要）
- `trace_player_placement()` を直接呼ぶ経路（`visualization/blender/export/placement.py` 742行付近、`placement_ranking.py` 585行付近）が、局所再配置の前の値を返す。保存メッシュとの照合で最大差 0.0836 m（許容 0.0001 m）になり `ValueError` で止まる。
- **直し方の要件**: 本番の組立、`trace_sink` の記録、`trace_player_placement()` の直接呼び出しのすべてが、**同じ1つの処理**から採用後の配置（局所再配置を含む）を得るようにする。経路ごとに再配置を足すのではなく、再配置を配置の処理の内側に入れるなど、重複しない形にする。`trace_player_placement()` を使う箇所をすべて洗い出し、PR本文に列挙する。
- **テスト**: 局所再配置が採用される合成ケースで、既存の書き出しテスト（保存メッシュとの照合）とランキングの経路が通ることを確かめるテストを加える。修正前に落ちることを確認してから直す。

## 2. FastHMR が利用者の明示指定を検査前に捨てる
- `configuration/pipeline.py` で `recipe=fasthmr` のとき8項目を一律に削除するので、`gvhmr_boundary_hold=broken` のような不正な値や明示の指定が黙って消える。
- **方針（親の判断）**: FastHMR は従来の配置（8項目は無効）に据え置く。研究は GVHMR 経路だけで検証したため。
- **直し方の要件**:
  - 不正な値は recipe に関係なく例外にする。
  - recipe の既定の解決（FastHMR では8項目が無効になる）と、利用者の明示指定を分ける。FastHMR で利用者が8項目を明示したら、黙って捨てずに、理由の分かる例外にする。
  - 方法は任せる（例: 8項目を GVHMR 経路専用の設定の節に置き、FastHMR では読まない。または recipe ごとの既定を設定ファイル側で持つ）。Hydra の既定値と明示指定を区別できない方法は使わない。
  - 実行識別への記録（`recorded_settings()`）が、実際に使った値と一致すること。
- **テスト**: 設定の入口で、(a) GVHMR の既定で8項目が有効、(b) FastHMR の既定で8項目が無効、(c) FastHMR での明示指定が例外、(d) 不正な値がどちらの recipe でも例外、を確かめる。

## 3. 公開済み v6 の README に従っても再生と採点を完了できない
- 評価コード（比較CLI・採点）は変えない。**文書で直す**。
- `evaluation/body_placement/README.md` に次を書く:
  - 公開済み v6 には新設8項目の記録がないので、現在の main での候補の再生には8項目を `--placement-overrides` で明示する必要がある。候補の例に、本番と同じ8項目（G90F45）の指定方法を示す。
  - 採点（`score`）の基準は、override が空の再生でなければならない。公開済み v6 の基準は、8項目が存在しない評価commit `9bdf7f649946b5942475cb6eb52db7cb39ac7c28` の checkout で、空の override で再生して作る。
  - 取り込みの照合のように、現在の main で無効値を明示した基準を作る場合は、`score` には使えず、NPZ の SHA-256 照合に使う。
- PR本文の「公開済み v6 の再生」の説明も同じ内容に揃える。

## 修正後の検証
- 1 で `reconstruction.py` などの配置の処理を変えるので、最終 HEAD で validation 11 clip の候補（8項目有効）と基準（8項目を無効値で明示）を再生し直し、E015 の receipt と NPZ の SHA-256 を11本ずつ照合する。`StageRecorder.finish()` も全11本で通す。
- 関連 pytest（身体配置、motion_alignment、設定、Blender 書き出し、ランキング、評価の再生）、規約テスト一式、pre-commit を通す。
- push して、PR本文の証拠を新しい HEAD に更新する。
- 修正した HEAD、各指摘の修正 commit と検証結果を報告して、PR の CI 完了前に `state: "done"` を返す。

## 守ること
- 評価の比較CLI・採点（`renderer_rotation` を含む）は変えない。研究記録（`knowledge/research/`）は書かない。GPU と test は使わない。
