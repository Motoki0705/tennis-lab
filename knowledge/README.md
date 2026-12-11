# Knowledge Control — 研究ライブラリ

実験の結果・考察・関連研究を Git で共有する。run ごとに結果を記録し、実験群は group にまとめる。
タスクごとの現在の判断から、根拠となる実験や論文を辿れる。

## 閲覧・検索

| 見たいもの | 入口 |
|---|---|
| タスクの現状・採用中の構成・次の実験 | [研究サマリー](summary.md) |
| 実験一覧・知識グラフ・論文と保存済み引用探索 | [Web UI の起動と操作](webui/README.md) |
| 論文の書誌・要約・読書記録・採録理由 | [読書ライブラリ](reading_library/papers/)・[検索 CLI](docs/reading-search.md) |
| 複数の実験をまとめた結果 | [レポート一覧](reports/)。実 RGB SLCS の教師・学習結果・採否は [結果レポート](reports/slcs-real-rgb.md) |
| 以前の判断の経緯 | [凍結した summary](history/summary-2026-11-05.md) |

CLI で実験を探すときは、`kg_query.py` の `find` で候補を絞り、`show` で根拠を読み、`metrics` で指標を並べる。
タスクや標準 pipeline の採用構成も照会できる。コマンド例は [検索・実験計画の手順](../.agents/skills/knowledge-control/SKILL.md#plan-an-experiment)。

## 記録・更新

| 作業 | 手順 |
|---|---|
| queue、Colab、過去ログ、手動実験の記録と修正 | [実験の記録・修正](../.agents/skills/knowledge-control/SKILL.md#record-or-correct-evidence) |
| 研究ごとの作業記録（`research/<slug>/`） | [research-sessionの研究記録](../.agents/skills/research-session/references/records.md) |
| 論文の登録・採録 | [会話からの登録](../.agents/skills/reading-library/SKILL.md#論文やメモを登録する)・[研究での採録](../.agents/skills/knowledge-control/references/record.md#related-paper) |
| 引用探索の実行・再開 | [引用探索の手順](../.agents/skills/knowledge-control/references/record.md#citation-exploration) |
| 現在の判断や標準 pipeline の checkpoint の更新 | [変更の完了手順](../.agents/skills/knowledge-control/SKILL.md#complete-a-knowledge-change) |
| run 成果物の保管・承認済みの削除 | [保存基準と削除記録](docs/artifacts-and-maintenance.md) |

タスク、関係の語彙、標準 pipeline の checkpoint と採用根拠は、次の登録簿で確認できる。

- [タスク登録簿](registry/tasks.yaml)
- [関係の語彙](registry/relations.yaml)
- [標準 pipeline の checkpoint 登録簿](registry/deployments.yaml)（`deployments.yaml`）

## 検証

- ライブラリ全体の構造と summary の検査、PR の比較元を指定した検証は [検証コマンド](docs/artifacts-and-maintenance.md#検証)。
- run bundle の実行スクリプトは [再現スクリプトの参照](docs/artifacts-and-maintenance.md#再現スクリプトの参照)。
- Web UI の lint・テスト・ビルドは [Web UI の検証](webui/README.md#検証コードの入口)。

## 保存仕様

以前の README の見出し URL は、以下の一覧の該当項目に移動する。

### [ノード・レジストリ・summary](docs/format.md)

- <a name="保存構造"></a>[保存構造](docs/format.md#保存構造)
  に、ノード・論文・成果物・レジストリの配置を示す。
- <a name="id連番ファイル名"></a>[ID・連番・ファイル名](docs/format.md#id連番ファイル名)
  で、ID とタスク内の採番・衝突時の扱いを確認する。
- <a name="ノードのfrontmatter"></a>[ノードの frontmatter](docs/format.md#ノードのfrontmatter)
  に、run / group のフィールド・関係・成果物参照の形式を示す。
- <a name="レジストリ"></a>[レジストリ](docs/format.md#レジストリ)
  で、各登録簿のフィールドと検査条件を確認する。
- <a name="summaryと履歴"></a>[summary と履歴](docs/format.md#summaryと履歴)
  に、現在の判断の記録範囲と更新時の契約を示す。

### [読書ライブラリと引用探索](docs/papers-and-citations.md)

- [読書ライブラリの保存形式](docs/papers-and-citations.md#読書ライブラリの保存形式)
  で、論文カード・メモ・関係の保存形式を確認する。
- <a name="引用探索文書の仕様"></a>[引用探索文書の仕様](docs/papers-and-citations.md#引用探索文書の仕様)
  に、探索で保存する論文文書と探索文書の構成を示す。
- <a name="入力値の境界条件"></a>[入力値の境界条件](docs/papers-and-citations.md#入力値の境界条件)
  で、日時と URL の受理条件を確認する。
- <a name="外部id同一視結合"></a>[外部 ID・同一視・結合](docs/papers-and-citations.md#外部id同一視結合)
  に、ID の正規化と同一文献への結合の規則を示す。
- <a name="論文文書-type-citation_paper-schema_version-1"></a>[論文文書](docs/papers-and-citations.md#論文文書-type-citation_paper-schema_version-1)
  で、書誌・本文取得状態・参考文献行の形式を確認する。
- <a name="探索文書-type-citation_search-schema_version-1"></a>[探索文書](docs/papers-and-citations.md#探索文書-type-citation_search-schema_version-1)
  で、探索の世代・中断・問題箇所・採録範囲を確認する。

### [run 成果物と保守](docs/artifacts-and-maintenance.md)

- <a name="run成果物の保存基準"></a>[run 成果物の保存基準](docs/artifacts-and-maintenance.md#run成果物の保存基準)
  で、保存する再現資料と容量・種別の制約を確認する。
- <a name="削除した成果物の記録"></a>[削除した成果物の記録](docs/artifacts-and-maintenance.md#削除した成果物の記録)
  に、削除記録の形式と既存参照の置き換え方を示す。
- <a name="履歴書き換え後のcommit参照"></a>[履歴書き換え後の commit 参照](docs/artifacts-and-maintenance.md#履歴書き換え後のcommit参照)
  に、Git 履歴整理後の参照更新手順を示す。
- <a name="移行検証"></a>[移行・検証](docs/artifacts-and-maintenance.md#移行検証)
  で、旧形式の移行と CI の検証範囲を確認する。
