# #2702 primary 第13ターン: 正式レビューの major 1件を直す

PR #3197（HEAD `d7a5b2692659cd6460123bbb45079a7324910466`）の正式レビュー第1回は major 1件だった。
- レビューの run: parent-2702-2cc1dd1af67b477db375aa9738e3f23a
- それ以外の点は確認済み:
  - 6,844画像・12条件の CPU 再集計が、公開 CSV と全件 parity の値に一致した。
  - 不合格の receipt は、明示した診断経路でしか受け付けられなかった。

## 指摘（原文）

> ノード000012の再現コミットで公開図表のSHA-256が一致しない
>
> 実行検証。ノード000012の `repro.commit` が指定する `b14791bb` の `compare.py` と固定済みの集計入力で再生成すると、`conditions.csv` のSHA-256は `b6c43c99…`、`pareto-detection.png` は `3a3897fa…` になり、公開値の `0a14e0f0…`、`69c8a754…` とそれぞれ異なりました。同じ入力を現HEADの生成コードに渡すと、両方の公開SHA-256と一致しました。`repro.commit` を最終生成コードを含む `26ce556a` に更新し、`b14791bb` は元のCPU集計ジョブの実行コミットとして記録してください。

親はこの指摘を採用する。

## やること

1. **node 000012 の repro を直す**
   - `repro.commit` を、公開した図表を生成したコードの commit `26ce556ada5a006bc868172f0e5609a1446298a3` にする。
   - `b14791bb530ee8c7bb65f3cb89d82da8845f104c` は、元の CPU 集計ジョブ（`20261202T044254Z_b8ecf3520f4b_codino-trt16-full-cohort-compare`）が実行された commit として、別の項目で残す。
   - 公開図表を `26ce556a` の生成コードで出し直す手順を、本文の再現手順にも書く。
2. **COMPARISON.md 85行目付近を直す**: ここでも `b14791bb` が出てくる。CPU ジョブの実行 commit と、公開図表を生成したコードの commit を区別して書く。
3. **他の hash も確かめる**: comparison-evidence.json、trt16-full-cohort-evidence.json、README など、生成元の commit を示す記録をすべて洗い出す。どれも、公開した hash を再現できる commit を指しているかを確かめる。
4. **実際に再生成して確かめる（CPU のみ）**: `26ce556a` の生成コードと固定済みの集計入力から、conditions.csv と pareto-detection.png を再生成する。どちらも公開 SHA-256 と一致することを確かめ、そのコマンドと結果を最終報告に書く。
5. **検証と commit**
   - merge-base に対する `kg_validate.py --check-summary`（ERROR 0）、pre-commit、関連テストを通して commit する。
   - **push はしない。** 前の数ターン、pre-push をローカルジョブで待っている間に自動再開の上限に当たり、止まっていた。push は親が行う（push 時の hook で pre-push が走る）。
6. `done` で返す。最終報告には次を書く。
   - commit の HEAD
   - 変えた箇所
   - 再生成のコマンドと、SHA-256 の照合結果

GPU は使わない。primary worktree と Co-DINO の assets は消さない。#2707 が commit 829cda0d と assets を読み取り専用で使っている。
