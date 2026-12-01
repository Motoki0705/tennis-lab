# #2855 ターン5: #2874 merge版との配列照合と、test起動条件の確定（testは開かない）

ターン4の結果（validation記録の下書き、比較動画）を受け取った。PR #2874 がmainにmergeされた（merge commit `5d7932225e3406ab3aa8b82aedba604483d81c2b`、merge時のHEAD `9f68aced0761b03e53ffc9d80ad58de6f269c676`。#2871 は完了）。#2742 の担当によると、採点に使う `src/tennis_scene/evaluation/body_placement/heading.py` と `stages.py` は、ターン3で使った `84f671cd` と merge時のHEADの間で差分がない。レビュー後の修正は、再現scriptの入力SHA-256照合、上流の出力配置への対応、複数人物の結合テストの追加で、validation 11本の集計値・出力NPZは修正前と一致したと聞いている。**このターンでもtestは開かない**（testのclipを読まない・指標を見ない）。PRはまだ作らない。

## 1. mainを取り込む

- 作業branchへ `origin/main`（`5d7932225` 以降）をmergeする。衝突があれば解消し、内容を報告する。
- ターン3から使っていた #2874 HEADの読み取り専用checkoutはやめ、作業branch内の `src/tennis_scene/evaluation/body_placement/` を使う。`heading.py`・`stages.py` のSHA-256が `84f671cd` のものと一致することを確かめる。

## 2. 配列ハッシュの照合

- mergeしたコードで、validation 11 clipの `heading_score_mask` と `reference_heading_rad`（計22配列）を、ターン3と同じ定義（dtype・shape・行順）で作り直し、`outputs/validation-2855/turn3-formal/heading-array-sha256.json`（SHA-256 `f4da52c191526598af971376b01ebe6571bffe146e59dd634bf5fe88d7ceb54c`）と配列ごとに照合する。
- **全22配列が一致した場合**: validationの指標・合否は変えない。`validation-record-draft.json` の評価コード・mask契約の参照先を、#2874 HEADからmain（merge commit `5d7932225`）とmerge後の評価コードのSHA-256へ更新する。比較CLIのtest起動条件（validation記録・評価コード・manifestの照合）を、testのclipを読まずに確認できる範囲で確かめる。
- **1つでも違う場合**: validation記録は更新しない。違う clip・配列、変わった行数と値の差を報告し、heading依存の指標（E0・E1・E2・E4・E5・E6のheading中央値・P95、135°・90°以上の差、ターン）をmerge版で再採点して採否規則を当て直し、結論（A0維持、E3省略、E5選定）が変わるかを報告する。親が判断する。

## 3. 記録

- mergeとvalidation記録の更新はcommit・pushしてよい（pre-commitを通す）。PRは作らない。

## 返すもの

照合結果（22配列それぞれの一致・不一致、ファイルのSHA-256照合）、更新したvalidation記録のパスとSHA-256、評価コードのSHA-256とmask契約の記述、test起動条件の確認結果、作業branchの完全なHEAD、処理時間とローカルジョブID。
