# 研究の現在地

- 研究ループは2026-12-03に終了した。実験予算15件（E001〜E015）に達して停止し、最終testと採用成果の取り込みまで完了した。実行中の実験・評価ジョブはない。 [最終報告](report.md) · [実験一覧](ledger.md)
- 研究issueは #3277、研究ループの子は #3308、評価の準備の子は #3307。固定条件は2026-12-03に保存した合意の第1版。 [研究issue](https://github.com/Motoki0705/tennis-lab/issues/3277) · [合意第1版](https://github.com/Motoki0705/tennis-lab/issues/3306#issuecomment-7362841320)
- 記録ブランチは `codex/research-meiji-player-gap-heading`、研究ループの終了時の記録PRは #3424。run 5件と実験記録を保存した付随PR #3309 は main に merge 済み（`e5323fdc4b5aa6f52fa5fd895e2fe0815c258c91`）。 [終了時の記録PR #3424](https://github.com/Motoki0705/tennis-lab/pull/3424) · [付随PR #3309](https://github.com/Motoki0705/tennis-lab/pull/3309) · [研究の group](../../nodes/tennis_scene/000191-group-i3277-meiji-player-gap-heading.md)

## 最終の best と取り込み

- E014（G90F45、実行commit `dded860a3caec44aceab5609a3c1347e408f3de3`）。E005 と E007 を合わせた E008 の後段に局所再配置を加えた。E011 で E008、E015 で G90F45 を独立再現した。 [E011](experiments/E011.md) · [E015](experiments/E015.md)
- 評価commit `9bdf7f649946b5942475cb6eb52db7cb39ac7c28`、公開 multiview-v6 と D0 評価manifest。公開版と同等性を照合した基準の再生に比べ、validation 11 clip では mesh 可用率99.665%→99.912%・消失46→13区間、最終test 11 clip では98.675%→99.097%・57→24区間。両 split で向きと全副指標は非劣性。E008 への向きの上積みは弱い参照と映像でのみ観測された。 [採用 run](../../nodes/tennis_scene/000190-run-i3277-gvhmr-local-refit-g90f45.md)
- 取り込みの子 #3403 の PR #3404 で標準 GVHMR 経路（`recipe=standard`・`ecpose`）の配置に G90F45 を有効にした。E015 が見つけた段階記録の不一致とレビューの major 3件を修正し、`8c7697a6f3676145aa21de2f652750f376d2ce2d` で main に merge した。取り込み版の validation は候補・基準それぞれの NPZ が E015 と11本すべて SHA-256 で一致した。 [取り込み PR #3404](https://github.com/Motoki0705/tennis-lab/pull/3404)
- 合意した予算は実験15件・3週間（2026-12-23まで）・並列3・GPU 0。消費は15件、2026-12-03の1日、GPU 0。最終testの扱いと CPU・worker の使用量は最終報告に記録した。 [消費した予算](report.md#消費した予算と取得できなかった項目)

## 取り込みで分かった残課題

公開済み v6 の配置設定には新設8項目がないため、現行の再生では8項目を明示する。採点の基準は空の override の再生に限るので、基準は固定評価commit `9bdf7f64` の checkout で作る。G90F45 を基準に再開するには、v6 の再生成か評価の再合意が要る。参照の符号の誤りと未解消の反転、固定されている再生範囲、FastHMR・`ecpose` の未検証範囲は最終報告に記録した。 [残課題と再開の条件](report.md#残課題と再開の着手条件) · [再生手順](https://github.com/Motoki0705/tennis-lab/blob/dd0ddc39e36057263cb6449673e37f7258e16f38/src/tennis_scene/evaluation/body_placement/README.md#meiji-multiview-v6-evaluation)

## 最終testの事前登録

事前登録は2026-12-03の commit `98187680048e4ab98b3ede6ba7e6b50c6e5f81ca` にある（登録時の `state.md` の SHA-256 は `99d37c7671f6867e778128adb53b1d96fdd3693c431c5cb417783f07cefc82ea`）。G90F45 は E014 の同点規則で選ばれ、E015 の再現後に1候補として登録した。8項目の設定と採点コマンドは固定版を参照。登録した G90F45 を test 11 clip で1回採点し、`meiji_player_gap_heading_v1` で `eligible=true` だった。 [事前登録の固定版](https://github.com/Motoki0705/tennis-lab/blob/98187680048e4ab98b3ede6ba7e6b50c6e5f81ca/knowledge/research/meiji-player-gap-heading/state.md#最終testの事前登録) · [最終test の実験記録](experiments/E014.md#最終test2026-12-03)
