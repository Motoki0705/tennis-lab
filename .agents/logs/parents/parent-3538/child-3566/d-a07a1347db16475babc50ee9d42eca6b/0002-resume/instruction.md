# 親の判断: #3575 のマージ後のmainを取り込む

#3575（#3565）は正式レビューの修正を経てmainにマージされた（merge commit `a8ade3ae3040181b3141a1ff6be2d8d06a101a7a`）。`origin/main` を作業branchにmergeして競合を解決する。積む先がなくなったので、PRのbaseは `main` にする。#3575 のPR本文の「変更点」に、契約・公開関数の差分がまとまっている。

競合の解決方針:

- **#3575 側の契約と挙動を正とする。** 対象:
  - `MetricDefinition.scope`、`MetricCell.condition`、`lib/contract/metric-comparison.ts` による一意性の検査
  - 失効した指標に対する `409 metrics_stale` と、一覧に付く状態
  - C16のSHA-256登録方式と、エンドが未解決のときの `null`＋理由
  - 認証側でこれらを書き換えたり、迂回したりしない。
- **認可を、取り込んだ経路と状態のすべてにかける。** 新しく増えた経路・応答（`409` を含む）も、未認証・未承認・停止中の利用者に、試合の存在や中身を漏らさない。認可の判定は `409` などの業務エラーより先に行う。この順序をテストで確かめる。
- Web専用スキーマのAlembicは、analyticsのrevisionと独立したまま保つ。

取り込み後:

1. Python・frontendの単体テスト・起動時検査・ブラウザ検証・型検査・lint・両モードのビルド・pre-commit・prepushを、新しいHEADで通す。
2. ready PRを `main` 宛てに作り、`Closes #3566` を書く。
3. 実Google OAuthの確認は資格情報の設定後になる。PR本文の未確認事項に、確認に必要な環境変数の名前だけを書く。値は書かない。
4. CI完了の確認は親に渡す。
