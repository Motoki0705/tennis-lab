# #3021 続きの指示（実装の PR と記録の PR を作る）

親が結果を確かめました。
- 保存したフレーム別の証拠（58本、SHA-256 照合済み）から、split 別の和集合の表と、区間別の7行の表を独立に再計算しました。すべての値が記録と一致しました。
- `missing_stage` を各マスクから計算し直した結果も、保存値と一致しました（不一致0）。
- 主な原因は2D受理です。事前登録の規則どおり、T32 の比較・test の採点・C6 の再評価は行いません。この判断で受け入れます。

2つの PR を作ります。PR CI の待機は親が行います。

## 1. 実装の PR
- branch `codex/parent-2748-issue-3021-primary`（HEAD `9c9afdc8`）を、最新の `origin/main` に合わせます。
  - main に取り込むだけで、force push はしません。
  - pytest（変更したモジュールのテスト）・Ruff・mypy を通してから push します。
- `--base main`、ready、本文は日本語にします。本文の先頭に `Closes #3021` を書きます。
- 本文に書くこと
  - `match_donor_frames` を `sample_ball` から切り出したこと。時刻の対応の規則（半開区間、半フレームの同点の扱い、共有境界）は変えていないこと。
  - `stages.py` の3つの関数の契約: 参照の出所、近傍の距離、受理の条件、欠落の段階の割り当て。
  - 追加したテストと、実行したテストの結果。
  - C7 の実データの1チャンクでの照合の結果。
  - 記録の PR の番号（2で作成後に本文へ追記します）。

## 2. 記録の PR
- branch `codex/parent-2748-issue-3021-record` に、最新の `origin/main` を merge します。
  - knowledge の番号が `origin/main` の `knowledge/nodes/tennis_scene/.sequence` と衝突する場合は、番号を振り直します。
  - `kg_validate`（`--check-summary --base-ref origin/main`）と `kg_repro_paths` を通してから push します。
- `--base main`、ready、本文は日本語にします。
- **閉じる指定（`Closes`・`Fixes`・`Resolves` など）は書きません。** 本文の先頭には `Refs #3021, #<実装の PR>` とだけ書きます。PR のタイトルとコミットメッセージにも、閉じる指定を入れません。
- 本文は手順書（`.agents/skills/parent-session/references/workers.md` の「ナレッジ記録PRの作成」）に従います。
  - `## 実行証拠` の節には、`json` のコードブロックを1つだけ置きます。
  - `head_sha` は、最終の記録の PR の HEAD の完全な SHA にします。
  - `command`・`exit_code`・`result` には、その HEAD で実際に実行した検証を書きます。たとえば、保存したフレーム別の証拠から24通りの集計を再計算し、保存した集計と照合したことです。
  - 補足は、別の `##` 見出しの節に書きます。
- 実装との対応を書きます。実装の PR の番号と HEAD、記録の作成時点ではマージ前であることです。

## 規則
- GPU は使いません。
- 共有 `.venv` で `uv sync` を実行しません。
- 互換 manifest は変えません。
- 公開する文書（PR・knowledge・コミット）に、ローカルの絶対パス・セッション ID・メールアドレスを書きません。

## 最終報告
- 実装の PR の番号と head の SHA
- 記録の PR の番号と head の SHA、knowledge のノードの番号と検証の結果
- 記録の PR の本文の実行証拠で、実際に実行したコマンドと結果
