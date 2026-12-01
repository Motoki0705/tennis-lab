# #3029 続きの指示（実装の PR と記録の PR を作る）

親が結果を確かめました。
- 2D受理の工程別の表を、C9 のフレーム別の証拠と照合して再計算しました。
  - 欠落のあるフレームの集合は、C9 の2D受理のフレームと完全に一致しました（不一致0）。
  - split 別・合算のフレーム数と視点数は、報告と一致しました。
- 集計 JSON の Auto の採点を確かめました。5条件と score-020 は判定0件、注釈ボールは終了原因30/26/1・得点チーム27/27/0 で、報告と一致しました。
- 事前登録の規則どおり、採用なしで受け入れます。test の採点・C6 の再評価・全長は行いません。

2つの PR を作ります。PR CI の待機は親が行います。

## 1. 実装の PR
- branch `codex/parent-2748-issue-3029-primary`（HEAD `3acd7157`）を、最新の `origin/main` に合わせます。
  - main に取り込むだけで、force push はしません。
  - 変更したモジュールの pytest・Ruff・mypy を通してから push します。
- `--base main`、ready、本文は日本語にします。本文の先頭に `Closes #3029` を書きます。
- 本文に書くこと
  - 各モジュールの役割と契約。
    - `acceptance.py`: 工程の割り当て。
    - `selection/multiview.py`: 視点間の選択。
    - `pair_triangulation.py`: 2視点の三角測量。
  - `selection/multiview.py` は、**本番の経路（`ball_points` の設定）には接続していない**こと。採用されなかったこと。検出器を学習し直した後の候補で、再び比べるために残すこと。
  - 追加したテストと、実行したテストの結果。
  - 記録の PR の番号（2で作成後に本文へ追記します）。

## 2. 記録の PR
- branch `codex/parent-2748-issue-3029-record` に、最新の `origin/main` を merge します。
  - knowledge の番号が衝突する場合は、番号を振り直します。
  - `kg_validate`（`--check-summary --base-ref origin/main`）と `kg_repro_paths` を通してから push します。
- `--base main`、ready、本文は日本語にします。
- **閉じる指定（`Closes`・`Fixes`・`Resolves` など）は書きません。** 本文の先頭には `Refs #3029, #<実装の PR>` とだけ書きます。タイトルとコミットメッセージにも、閉じる指定を入れません。
- 本文は手順書（`.agents/skills/parent-session/references/workers.md` の「ナレッジ記録PRの作成」）に従います。
  - `## 実行証拠` の節には、`json` のコードブロックを1つだけ置きます。
  - `head_sha` は、最終の記録の PR の HEAD の完全な SHA にします。
  - `command`・`exit_code`・`result` には、その HEAD で実際に実行した検証を書きます。
  - 補足は、別の `##` 見出しの節に書きます。
- 実装との対応を書きます。実装の PR の番号と HEAD、記録の作成時点ではマージ前であることです。

## 規則
- GPU は使いません。
- 共有 `.venv` で `uv sync` を実行しません。
- 互換 manifest は変えません。
- 公開する文書に、ローカルの絶対パス・セッション ID・メールアドレスを書きません。

## 最終報告
- 実装の PR の番号と head の SHA
- 記録の PR の番号と head の SHA、knowledge のノードの番号と検証の結果
- 記録の PR の本文の実行証拠で、実際に実行したコマンドと結果
