# #2855 ターン6: testの実行と、事前登録した規則の適用

ターン5の照合結果を受け入れた。親が採否規則・選定・固定物を #2743 に事前登録した: https://github.com/Motoki0705/tennis-lab/issues/2743#issuecomment-7272594129 （記録時刻 2026-11-30T08:11Z）。**このターンでtestを開く。**

## 1. testの実行

- 比較CLIで、validation記録 `validation-record-draft.json`（SHA-256 `47e93ff80358a51df17dee35900240b97e19185c481afb22835609c0aab63896`）、比較CLIの `src` 集合 `c11bca37007d3062f357b57102946cdade678b6ddf9ea2945fe08f47e60281e8`、評価manifest `6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609` に照合したうえで、test 11 clip に E0・E1・E2・E4・E5・E6 を1回だけ通す。E3は省略（事前登録の理由）。
- コード・設定・閾値・採点maskは変えない。照合が `matched` 以外なら実行せずに報告する。実行後にコードや設定を変えて再実行しない（失敗した場合は、原因と、再実行してよいかの判断材料を報告して止まる）。
- heading参照はmain（`5d7932225`）の `heading_score_mask`・`reference_heading_rad` を使う。testの22配列のSHA-256も記録する。
- 処理は `parent.local_jobs start` でCPUで動かし、`waiting: local` を宣言する。

## 2. 規則の適用

- 事前登録の規則をそのまま当てはめる。各構成・各条件について、点推定・95%区間・上限値・合否を表にする。
- 選定は validation で決めたもの（向きA0、補完E5）。test では E5 が C の全条件を満たすかを確かめる。E1・E2・E6 の結果は報告のみ（選定を変えない）。
- 副指標（角加速度・jerk、急変、人工スパイク、可用率、連続消失長、補完した区間・frame数、mesh gate相当を通過した補完frameの割合）も validation と並べて出す。
- validation と test で結論や大きさが大きく違う指標があれば、clip別の内訳で理由を調べて報告する（規則や選定は変えない）。

## 3. まだしないこと

- knowledgeの記録PRはまだ作らない（最終採否は人間の動画確認の後）。結果・証拠は outputs と #2855 のコメントに残す。
- 比較動画は作らない（形式は人間と相談中）。

## 返すもの

test の比較表（validation と並べて）、規則の適用結果（条件ごとの値・95%区間・合否）、E5の採否判定案、clip別の気になる点、testの配列ハッシュ、ジョブID・処理時間、担当branchの完全なHEAD。
