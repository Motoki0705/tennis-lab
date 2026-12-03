# #2855 ターン7: 不採用の結論での記録PR（#2855を閉じる）

ターン6のtest結果を受け入れた。2026-12-01に人間が方針を決めた（#2743 の[合意変更の通知](https://github.com/Motoki0705/tennis-lab/issues/2743#issuecomment-7307205780)、[人間の方針](https://github.com/Motoki0705/tennis-lab/issues/2743#issuecomment-7303330909)）。

- 向きは A0（現行維持）、欠落補完は E4/E5 とも**不採用**。E5 は事前登録の基準を test で満たしたが、mesh可用率の増分が +0.176 pp にとどまり、補完53 frameのうち現行mesh gate相当を通ったのは1 frameだった。人工欠落での改善と実データの品質を区別する。
- 標準pipeline・renderer・Blender exportには組み込まない。採用のための人間の動画確認も行わない。**比較動画の作り直しはしない**。ターン4の validation 8本を研究の証拠として保存する。
- B1（観測に裏付けのない向きの急変の判定・修正）は #2743 では実装しない。次回改善候補 `I-2743-discovery-4ab6ac04184a3344` として記録済み（下書きの子 #3118 は not planned で閉じた）。E3 は、事前登録の省略理由（持続する逆向き0件）に加え、この経緯を書く。
- 実装済みの比較部品と実験成果は削除しない。不採用の理由・限界と再現手順を knowledge に残す。

## 1. mainを取り込む

`origin/main` を取り込む。#2874 の再公開を直した #2993（`45bca3973`）で `stages.py` の import の形が変わり、SHA-256 は変わるが、heading の計算は変わらない。test は HEAD `4004ac4acaf086a8511c62695fb6c29200720387` で実行したことを記録に残し、取り込み後のHEADで比較CLIのテストと規約テストが通ることを確かめる。

## 2. PRを1つ作る（通常PR、正式レビューあり）

- 比較CLIで E6 を公開する commit `dc1e2454` の src・テストの変更と、knowledge の記録を同じPRに入れる（実装と記録が混ざるので通常PRにする）。PR本文は日本語で、`Closes #2855` と `Refs #2743` を書く。
- knowledge の記録（例 `knowledge/runs/run-i2743-player-motion-ablation/`）は [knowledge-control skill](.agents/skills/knowledge-control/SKILL.md) に従う。node番号は main の `.sequence` より大きくし、merge前に main が進んだら振り直す。中身:
  - 構成（E0〜E6と2×2、各設定）、validation と test の比較表、clip単位のペア付きbootstrap、事前登録した規則と記録時刻（2026-11-30T08:11:31Z）と test の起動時刻（08:16:53Z）、test の参照配列のハッシュ。
  - 採否: 向きA0、補完不採用、E3省略、B1は次回改善候補。人間の方針とその理由、評価の限界（幾何参照は独立GTではない、人工破損は元推定への復元一致度）。
  - 比較動画の目録（ターン4の8本: ファイル名・窓・frame範囲・SHA-256・保存先）。動画本体をgitに入れるかどうかは knowledge の保存規則に従う。
  - 再現手順（入力manifest、コードSHA、ジョブID、所要時間、未来参照量）。
- 既存の `knowledge/runs/run-i2743-player-motion-d0/` との重複は書かずにリンクする。

## 3. 引渡し

必要なローカル検証とpre-commitを通してcommitし、共通指示の規約テストを実行してからpushする。ready PRの番号・完全なHEAD・規約テストを含む検証結果を報告して、PR CI完了前に `state: "done"` を返す。
