# #3002 実装指示（C8: デモ用に、GT を最大限に使った統計 DB を作り、SQL ダンプで渡す）

子 Issue #3002 の本文（`gh issue view 3002`）の目的・範囲・受入条件を満たします。人間との合意は、#2748 のコメント（2026-11-30「人間との合意: デモ用の GT 統計 DB（C8）」）にあります。

人間はデモを早く作りたいので、**ダンプを渡すことを最優先**にします。

## 人間が決めたこと
- モードは GT だけ。対象は `meiji_4cam/video_000` の multiview-v5 の69クリップ、oracle 境界。
- **最大化**
  - 終了原因・サーブ試行の GT は、確信度 `high` に加えて `medium`・`low`（AI の下書きを含む）も採用する。
  - 幾何のライン判定の候補も、参考推定として統計に入れる。
  - 各セルに、推定種別と出典を残す。
- 人手の新しい注釈がないと埋まらない指標は、空欄のまま残し、理由を一覧にする。
- 成果物は、PostgreSQL の `pg_dump`（plain SQL、スキーマとデータ）。

## 起点
- **C5 の比較の再現**（記録 branch `origin/codex/parent-2748-issue-2939-record`、`knowledge/runs/run-i2939-meiji-analytics-comparison/`）
  - `repro.sh`・`prepare.sh`・`v5-pins.sh`・`compare.sh`
  - GT の取り込みから統計の生成までの手順と pin が、ここにあります。C5 の記録はまだ main に入っていないので、この branch から読みます。
- C5 の実装は main にマージ済みです（`bcd0ec5e`）。
- C5 の実行で使った入力（`DATA_ROOT`、v5 のリリース、C1 の参照、`LINKS_DIR` など）の場所は、C5 の worktree（`.claude/worktrees/parent-2748-issue-2939-primary`）の outputs と、記録の README の再現の節で確かめられます。
- analytics の README の「GT」「Hybrid」の方針（`--input-policy`、`line_call` の `geometry`）と、C1 の終了原因・サーブ試行 GT の最低確信度の設定を、先に読みます。

## やること
1. **調査**: 次の2つが、既存の CLI・方針の設定でできるかを確かめます。
   - 確信度 `medium`・`low` の終了原因・サーブ試行の GT を採用すること
   - 幾何のライン判定を、GT の統計に参考推定として入れること
   - 今の README では「Geometry line calls remain diagnostic in this version」とあります。C5 の比較では、別の288セルの診断（GT で参考推定284）として出ています。
2. **できない部分の実装**
   - 明示した方針の選択肢として、`src` に実装します。
   - GT の既定の挙動（`high` だけ、ライン判定は診断）は変えません。
   - 静かなフォールバックはしません。
   - 統計の定義（指標辞書）は変えません。
   - テストは設計してから書きます（`tests/README.md`）。
3. **DB の構築**
   - 専用の PostgreSQL 17 のコンテナを起動します（名前は `parent-2748-c8-pg` など、使っていないポート）。
   - Alembic head の空の DB に、GT を最大化した設定で69クリップを取り込み、統計を生成します。
   - 確信度 `high` だけの GT も、比較のために生成します。別の DB でも、同じ DB の別の生成でも構いません。どちらにしたかを書きます。
     - 渡すダンプは、最大化した GT の DB です。
     - 比較用を同じ DB に入れる場合は、デモで区別できる識別子（生成の ID・方針）を説明に書きます。
4. **ダンプと検証**
   - `pg_dump`（plain SQL）を、版付きの outputs（例: `outputs/c8-gt-max-demo-db/v1/`）に置きます。
   - 空の PostgreSQL 17 に復元します。復元した DB と元の DB から統計を書き出し、バイト一致することを確かめます。
   - ダンプの SHA-256 を記録します。
5. **説明の文書**: ダンプの隣に `README.md` を置きます（日本語）。
   - 復元の手順
   - デモで読む表・ビューと、問い合わせの例（SQL）
     - 試合・クリップ・ポイントの一覧
     - 選手・ペア・チームごとの統計
     - 各セルの推定種別と出典
     - クリップと4視点の動画の対応に使う列（クリップ ID、フレーム範囲など、DB にあるもの）
   - 入力の pin（manifest の SHA-256、試合設定、ラベルの版、実装の HEAD）
   - 指標ごとのセルの数（`high` だけの GT と並べる）
   - 空欄の指標と理由（必要な注釈やモデル）
6. **記録**
   - knowledge の run を記録します。
     - 番号は、記録を作る時点の `origin/main` の `knowledge/nodes/tennis_scene/.sequence` より大きくします。C8 は 150 から使います。
     - branch は `codex/parent-2748-issue-3002-record` です。
   - ダンプ本体は Git に入れません。記録には、SHA-256・サイズ・置き場所の相対パス・再現の手順を書きます。
7. **PR**
   - コードを変えた場合は、実装の PR を作ります（`--base main`、ready、本文は日本語、`Closes #3002`）。
   - 記録の PR は、実装のマージ後に、親が指示します。
   - コードを変えなかった場合は、PR を作らずに報告します。

## 規則
- GPU は使いません。
- 共有 `.venv` で `uv sync` を実行しません。
  - PostgreSQL のテストには、`uv.lock` の版の `sqlalchemy`・`psycopg`・`alembic` を別の dir に展開し、`PYTHONPATH` で渡します。repo の `.claude/worktrees/parent-2748-issue-2914-primary/outputs/analytics-test-deps` に、展開済みのものがあります。
  - mypy の `MYPYPATH` には、その3パッケージだけを symlink した dir を渡します。
- 互換 manifest（`pipeline/provenance/*_cache_compatibility.json`）は変えません。
- 公開する文書（PR・knowledge）に、ローカルの絶対パス・セッション ID・メールアドレスを書きません。
- 作業が終わったら、DB のコンテナを止めます。ダンプは残します。

## 最終報告
- ダンプの置き場所（worktree からの相対パス）・SHA-256・サイズ
- 復元とバイト一致の結果
- 指標ごとのセルの数の比較表（`high` だけと、最大化）
- 空欄の指標と理由
- コードの変更の有無と、PR の番号
- 記録の HEAD
