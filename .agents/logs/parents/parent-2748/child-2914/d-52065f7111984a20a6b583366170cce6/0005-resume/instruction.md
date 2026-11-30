# PR #2919 親の追加修正：結果に依存する確定経路を率から外す安全側ルールと、CI 失敗の修正

対象: #2919 の現 HEAD `c9d76f7a4ffc1b4451e0dfe587b3bd5b5c530d4a`（major 8件の修正済み）と記録 PR #2921。同じ branch に追加 commit で修正して push する。修正前に `git fetch origin` し、main が進んでいれば取り込む。

## 背景（人間との合意、2026-11-30）
#2748 の方針が更新された。最終目標は、注釈なしで映像から統計を作る Auto 経路で、GT は評価・訂正専用。#2919 は「確認済みの値だけを使う版」としてマージする。GT・幾何ライン判定の接続や、率の「算出不可・参考推定・上下限」の区別は、後続の子 Issue で行う。この PR では次の2つだけを入れる。終了原因 GT のアダプターや、S4 の幾何判定（`landing_result`）を確定値として使う変更は、この PR に入れない。

## 1. 結果によって確定できるかどうかが変わる単位を、率の分母から外す
- 問題: v5 の監査で、`conditional.landing_out_*` は 72 セルすべてで分子0だった。インは「相手が返球した」ことで確定するが、アウトは手動のライン判定がないと確定しないからである。`shot.terminal_error_rate` も同じで、失敗として確定するのは V4 のネットだけで、アウトによる失敗は確定しない。このため、確定できた部分集合の率が結果の側に偏る。
- 原則: 率の各単位について、分子の述語（in/out、成功/失敗、in/fault、終了原因の分類など）の値を決めた**確定経路**を記録する。
  - 結果に依存しない経路: どちらの値も出しうる経路で、使えるかどうかが値に依存しないもの。例: 手動のライン判定、手動の終了原因、確認済みスコアと打球列の両方が揃った場合。
  - 結果に依存する経路: 片方の値しか確定できない経路、または使えるかどうかが値に依存する経路。例: 「相手が返球した → 初回着地はイン」「V4 のネットイベント → ネットミス」。サーブ番号がその試行自身の結果で決まる場合は、major 0 で対処済み。
  - 結果に依存する経路でしか値が決まらない単位は、分母からも分子からも外す。除外理由として `outcome_dependent_confirmation` と経路名を付ける。結果に依存しない経路で値が決まった単位は残す。
  - 全単位が除外されたセルは `unavailable` にし、通常の欠測と区別できる理由を付ける。
- 必ず対処する指標: `conditional.landing_out_rate`、`shot.terminal_error_rate`、`conditional.shot_error_rate`、`point.terminal_cause_count`。`point.terminal_cause_count` は、ネットと DF は確定するがアウト系の原因は確定しないので、原因が既知の部分集合が原因の種類で偏る。
- 31指標すべてを監査し、ほかの率・割合にも同じ原則を当てはめる。少なくとも次は経路の対称性を確認する。
  - `return.in_play_rate`
  - `serve.first_in_rate`、`serve.ace_rate`、`serve.double_fault_rate`: 保留された試行が fault と相関していないか。
  - `conditional.point_win_rate`、`conditional.landing_point_win_rate`: 着地を観測できたかどうかが結果に依存していないか。たとえばネットにかかった打球には着地がない。
  - 問題がない指標は、そう判断した理由を対応表に書く。
- 「指標 × 確定経路 × 結果に依存するか」の対応表は、コード内の定数1か所を正本にする。README には原則と、その定数の場所への参照だけを書き、内容を2か所に書かない。major 0 で作ったサーブ番号の確定根拠別の計数の仕組みを一般化して使い、似た仕組みを2つ作らない。
- 保存セルとエクスポート（JSON/CSV）に、確定経路別の計数（候補、採用、除外とその理由）と対象集団を出す。`metrics evidence` から、除外した単位も理由付きで辿れるようにする。
- 母集団が変わる指標は定義版を上げる（現在 "2" のものは "3"）。旧版レコードを拒否する既存の仕組みをそのまま使い、互換層は作らない。
- 回帰テスト（修正前に失敗し、修正後に通ることを確認する）:
  - 返球で確定したインの打球が複数あり、アウトで終わった打球に手動のライン判定がない入力: `conditional.landing_out_rate` が 0/N にならず、理由付きで除外されること。手動のアウト判定（結果に依存しない経路）を加えると、その単位だけで値が出ること。
  - 返球で確定した成功と V4 のネットミスがある入力: `shot.terminal_error_rate` が偏った値を出さないこと。
  - ネットで終わった失点と、原因不明のアウト失点がある入力: `point.terminal_cause_count` のネット比率が、原因既知の部分集合から偏って出ないこと。

## 2. PR CI の失敗：分析側の境界検査
- `tests/e2e/development/test_architecture_boundaries.py::test_tennis_scene_dependency_boundaries[analytics]` が失敗している。原因は `src/tennis_scene/analytics/db/statistics.py:33` の `src.tennis_scene.clip_studio.timeline` の import（CPU tests (6)）。
- `clip_studio/timeline.py` は標準ライブラリだけに依存する時刻→フレームの計算で、GUI やエクスポーターに依存しない。親は、`TENNIS_SCENE_ANALYTICS_IMPORT_ALLOWLIST` に `"clip_studio.timeline"` を理由付き（例: 「プロジェクト共通の同期規約で、全体時刻を元動画フレームへ写す」）で加える方針を採る。ほかの禁止先への依存を増やさないこと。
- 境界検査のファイル全体をローカルで実行し、通過を確認する。

## 3. 検証
- 最終 HEAD で次を実行する: analytics の単体テスト、PostgreSQL 結合テスト、`db check`、`tests/e2e/development/test_architecture_boundaries.py`、変更した Python の pre-commit（Ruff・mypy）。
  - 共有 `.venv` で `uv sync` を実行しない。PostgreSQL 用の依存は、`uv.lock` で固定された版を Git 管理外へ展開し、`PYTHONPATH` で渡す。
  - 1分以上かかる処理は `parent.local_jobs` で起動する。
- multiview-v5 全69 clip の最終監査（7工程）をやり直す。
  - 影響した指標ごとに、確定経路別の計数と、修正前後のセル状態（complete / partial / unavailable）の変化を PR 本文に書く。
  - 2回の再生成のバイト一致と、元フレームの照合もやり直す。
- キャッシュ identity: analytics とテストだけの変更であることを確認する。PR 本文の digest 差分（互換 manifest 適用後の digest の変化）を更新する。互換 manifest 12件は byte-identical のまま。
- 記録 PR #2921 の監査結果・README・knowledge ノードを最終 HEAD の結果に更新し、本文の実行証拠を更新する。
- #2919 の本文に、この PR は「確認済みの値だけを使う版」であることと、GT と幾何の接続は #2748 の後続子 Issue で行うことを書く。

## 完了時の報告
次を PR 本文と報告に書き、PR CI の完了前に `state: "done"` を返す。
- 1 と 2 の対処（変更ファイル、対応表の場所、追加した回帰テスト、修正前に失敗したことの確認）
- 最終 HEAD（#2919・#2921）
- 検証結果（件数・所要時間）
- 69 clip 監査の数値の変化
