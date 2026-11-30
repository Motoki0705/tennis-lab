# #2914 正式レビュー前の親指摘と S3 との先行統合（PR #2919）

対象 HEAD `bf8058f3ce871914c5bb22db3adc3c9cfcfd852a`。正式レビューはこの修正の後に依頼する。

## 指摘 1（必須）: 打球帰属の独自実装を削除し、S3 の `shot_attributions` を唯一の入力にする
- `statistics_attribution.py` の `AttributionReader.shot()` は、`shot_attributions` が無いときに、S2 打者と `player_identity_maps`・`team_pair_assignments` から帰属を独自に計算する経路を持つ。この経路は S3（PR #2917 の `identity/attribution.py`）の帰属規則と異なる（例: 元の V4 イベントフレームではなく `frame ± frame_uncertainty` の窓を使う）。同じ帰属に2つの規則があり、入力の有無で挙動が変わる。指示の「S3 の帰属を独自に再実装しない」と、repo の「静かなフォールバックの禁止」に反する。
- この経路を削除し、打球の個人・ペア・A/B の帰属は S3 の `shot_attributions` 行（`export_records()` が返す、#2917 README「Shot attribution for readers」の契約と `SHOT_ATTRIBUTION_FIELDS`）だけから読む。
- `shot_attributions` に対象打球の行が無い場合は、空の `Attribution()` にせず、理由（例: S3 の根拠が無い）を個人・ペア・チームの各 missing reason に入れる。identity 系テーブルに行があるのに `shot_attributions` が無い入力は、今と同じく拒否する。
- `point_pairs`・`singles_receiver` が `team_pair_assignments` を読んでポイント単位の対応を取るのは、保存済みの S3 行を読むだけなら残してよい。ただし、ペアやコート側を幾何から再判定していないことを確認し、README の S5/S6 の節で、どの S3 の列を読むかを1か所に書く。
- 単体・PostgreSQL の fixture は、帰属を計算させずに、S3 の契約どおりの `shot_attributions` 行を直接与える形に直す。個人・ペア・チームのそれぞれが欠ける行（理由付き）、`hitter_scene_lineage_mismatch` の行を含める。

## 指示 2: S3 との先行統合（push しない）
- 同じ worktree で、`origin/main` に PR #2917 の HEAD（`git fetch origin pull/2917/head`）と本ブランチを統合した一時ローカルブランチを作る。push も PR 作成もしない。終わったら PR ブランチに戻し、一時ブランチは削除する。
- その統合状態で、multiview-v5 全 69 clip を PostgreSQL に取り込み、`identity` → `attributions` → `metrics generate` → `metrics evidence` を通す。個人・ペア・サーブ試行を使う指標の抽出可能率・計数・保留理由を確かめ、2回の再生成が一致することを確認する。
- 統合で見つかった #2919 側の不具合は本ブランチで直す。#2917 のファイル（`analytics/identity/`・`db/identity.py`、#2917 が変えた README の節）は編集しない。#2917 側の問題と思われるものは、再現手順と一緒に報告へ書く（親が #2917 の正式レビューへ渡す）。
- この段階の数値は、#2917 のレビュー後に変わる可能性がある。記録 PR #2921 にはまだ反映しない。

## 補足
- PR #2918（#2913 の記録）も `knowledge/nodes/tennis_scene/000119-*` と `.sequence` を追加している。#2921 はマージ順に応じて後から番号を付け替える。今回は対応不要。
- #2917 のマージ後に、親が main の取り込み・最終の実データ監査・#2921 の更新を指示する。今回はそれを待たずに終える。

## 検証と報告
指摘 1 の修正後の HEAD で、analytics の単体テストと PostgreSQL 結合テスト、変更した Python の pre-commit（Ruff・mypy）、`db check` を実行する。共有 `.venv` で `uv sync` を実行しない。PR 本文の「統合と残作業」と検証欄を最終 HEAD に合わせて更新する。報告には、削除した経路と fixture の変更、先行統合の主要な数値、#2917 側に疑われる問題、最終 HEAD を書き、`state: "done"` を返す。
