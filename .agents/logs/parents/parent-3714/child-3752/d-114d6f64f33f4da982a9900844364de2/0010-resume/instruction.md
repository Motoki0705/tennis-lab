# 正式レビューの指摘9件（PR #3799）の修正の続き

修正コミット `c9400fcc6db349cffeceb1c6dec183e4f7032352` の push 後、待機していたローカル job 5件はすべて終了値0で終わった（push 前規約418件、回帰1,033件、`repair-measure`、`repair-standard-v6`、`repair-demo-web`）。レビュー進行の自動再開は「検証の待機中に PR HEAD が変わった」で止まり、親が各指摘の修正を確認して進行へ渡す形になった。親が確認できるように、次を仕上げて返す。

1. **指摘ごとの対応の報告**: B1〜B9 のそれぞれについて、修正した箇所、追加・変更したテスト、現在の PR HEAD で通った検証（コマンドと結果）を1つずつ書く。
2. **B5（変わったセルの原因別の集計）**: `repair-measure` の結果に `changes_without_measured_policy_cause`（reviewed_sequence で値の変化52セル・値なし→あり4セル、annotated_sequence で53・1・2セル）が残っている。これらのセルが何によって変わったのかを、セルの分子・分母の差から特定して示す。原因を特定できないセルを「方針由来」に数えない。記録 PR #3800 の `measure.py`・`compare.py`・集計を更新して push し、新しい HEAD で `kg_validate.py` と `kg_repro_paths.py`、再現を通す。
3. **B7（固定済みの方針での1回限りの test 採点）**: `frozen_policy` の経路で、#3737 の固定済み方針（reviewed_sequence、台帳 SHA-256 `83c20a84…`）の台帳 SHA-256 が明治 V6 で復元できることを、読み取り専用で採点の予約直前まで進めて確かめる。test の採点と予約は実行しない。Auto の固定済み方針も同じように確かめる。
4. **B2**: `statistics_mode` を持たない旧い方針（#3737 の固定済み方針）を、系列の構成の統計に渡したときの挙動を明記する。拒否するなら、V6 の標準構築（`build-v6.sh`）で使う方針をどれにするかを README に書く。
5. 修正で PR HEAD が変わる場合は、変更後の HEAD で回帰と push 前の規約検査を通す。

報告の最後に、現在の実装 PR と記録 PR の完全な HEAD を書く。
