# テニス知識コーパス基盤

審査した公開資料を取得し、出典と照合できる本文、知識項目、学習shardを同じ版IDで管理する。知識体系、利用条件、監査、本文の配置は設計正本に従う。 [DESIGN.md](DESIGN.md)

## 取得と抽出

repoルートでロック済みのプロジェクト環境を使う。既定の保存先はcheckoutの `data/tennis_domain_corpus` で、worktreeでは共有の `data` を使う。利用条件・アクセス経路・許可根拠を確認し、`SourceCandidate` 型のJSONを用意する。URLだけ確認した資料は `SourceRecord(status="candidate", ...)` として台帳に登録できる。根拠が未確認の候補を取得器へ渡すと `held` で記録する。

新規版は `CorpusStore(version, create=True)` で作成し、既存版は `CorpusStore(version)` で開く。台帳を含む可視版が退避済みの場合は、storage tierの `hydrate` で復元してから開く。 [storage tierの復元手順](../../../../.agents/ops/storage_tier/README.md)

```python
from pathlib import Path

from src.tasks.event_vlm.domain_corpus.collector import Collector
from src.tasks.event_vlm.domain_corpus.extract import extract
from src.tasks.event_vlm.domain_corpus.schemas import SourceCandidate
from src.tasks.event_vlm.domain_corpus.store import CorpusStore

store = CorpusStore("pilot-v1", create=True)
candidate = SourceCandidate.model_validate_json(
    Path("reviewed-source.json").read_bytes()
)
record = Collector(store).collect(candidate)
if record.status == "acquired":
    document = extract(store, record.id)
    print(record.id, len(document.sections), document.empty_pages)
else:
    print(record.id, record.status, record.reason)
```

`Collector` はURLへ直接GETし、User-Agentは `CorpusCollector/1.0`。タイムアウト10秒、robots上限512 KiB、本文上限32 MiB。サービスが長い間隔を指定しているときは `min_interval_seconds` を上げる。ホスト別のロックと直近の取得時刻は版間で共有する。保留・除外は台帳の理由を確認する。取得済みIDに同じ審査入力を渡すと、原文ハッシュを照合して既存取得を再利用する。上流や審査情報の変更は別の版IDで記録する。

HTMLは `main` / `[role=main]`、`article`、`body` の順に選ぶ。出版者のページ構造に合わせて `extract(store, record.id, html_selector="...")` で範囲を限定できる。指定したセレクタが見つからなければエラーになる。PDFは文字層を使ってページ番号を保持する。取得後に、題名・本文量・節構成・図表・版を原文と照合する。

収集監査CLIは、可視版の `collection-manifest.json` の `clean_sha256` を使って、未選定分を含む非公開cleanファイルの一覧とバイト単位のSHA-256を照合する。固定版の訂正は新しい版IDで記録する。規則セルの選定では補助資料にも適用範囲と分類を付ける。一般の公式根拠とその独立補助資料を出典数に数え、大会限定・版未確定・部分根拠・分類漏れの理由を監査結果に残す。

## 重複検査とshard

- `dedup.scan_duplicates(documents)` と `scope="section"` で文書・節を検査する。`representatives` は保持対象、`exact` は完全一致の来歴、`review` はMinHashまたは長い一致部分の候補。`MinHashProfile` を言語別に指定し、使用値を版に残す。審査で置換可能と確認した近似対は `confirmed={除去するUnitRef: 保持するUnitRef}` に直接対応を指定する。
- `store.save_knowledge(item)` は `KnowledgeItem` の出典IDが取得済みであることを確認する。元のURLは `store.source(citation.source_id).url`、具体箇所は `citation.locator`。
- `training.validate_training_rows(rows, store.sources(), assignments)` に版の全行を渡し、shardをまたぐ完全一致本文、グループ、派生元のsplitを検査する。`assignments` は出典IDを `SourceAssignment` に結ぶ。確認後にsplit単位で分け、`training.write_shard(store, filename, rows, assignments)` でJSONLまたはParquetに保存する。既存shardと同じ名前を指定するとエラーになる。

## 出典付き教材とN版・M版

`curation_jobs` は収集manifestと選定のSHA-256、確認した原資料グループ、評価資産の一覧を計画JSONから読む。収集版の原文を照合し、標準抽出を再実行する。OCR済み資料は収集時の原文・正規化本文のSHA-256を照合する。定型行を取り除き、保持した章節とsplitを `clean-manifest.json` に固定してから、trainの章節を領域別に渡す。

```bash
.venv/bin/python -m src.tasks.event_vlm.domain_corpus.curation_jobs prepare --plan "$CORPUS_PLAN"
.venv/bin/python -m src.tasks.event_vlm.domain_corpus.curation_jobs pilot --plan "$CORPUS_PLAN" --hub-cache "$TENNIS_VLM_HUB_CACHE"
.venv/bin/python -m src.tasks.event_vlm.domain_corpus.curation_jobs remaining --plan "$CORPUS_PLAN"
.venv/bin/python -m src.tasks.event_vlm.domain_corpus.curation_jobs release --plan "$CORPUS_PLAN" --hub-cache "$TENNIS_VLM_HUB_CACHE"
```

pilotとremainingは共通ランナーで領域ごとに候補を作り、別のセッションで候補文・知識項目・原文の章節を検査する。pilotの除外率と確認済み知識ID当たりの使用量を計測してからremainingを起動する。長時間処理はローカルジョブとして実行できる。実行記録、審査結果、除外一覧と本文は所有者専用の `.private/<version>/` に保存する。

収集版を差し替える場合は別の出力版で計画を固定する。`pilot_predecessor` を指定すると、旧版で採用済みの候補を新版の章節・台帳・適用範囲に再照合する。参照できなくなった章節と候補は再照合ログに記録する。費用の累計には旧版の試行も含める。

releaseは固定した候補と審査を再生する。証拠と照合できた知識項目、原文の範囲、合成教材の文を採用する。N版は原文由来のみ。M版はN版の全原資料グループを維持し、Qwen3.5-4B本文tokenで自然文80%・合成20%になる章節のうち、本文tokenが最大の組を選ぶ。両版のshardのSHA-256、出典と採用文の対応、4 tokenizerの本文token数、知識密度と条件・例外の保持率を可視版のmanifestに記録する。 [固定tokenizerの準備](../vlm_inputs/README.md#environment)

## Codex実行の費用記録

収集・整備・監査の各工程で、成功・失敗を含む[共通ランナーの `result.json`](../../../../.agents/ops/lib/README.md) を全件集める。`load_codex_run_cost(path)` で読み、`summarize_codex_cost(runs, verified_knowledge_ids)` のJSONを版の工程別メタデータに保存する。

```python
from pathlib import Path

from src.tasks.event_vlm.domain_corpus.costs import (
    load_codex_run_cost,
    summarize_codex_cost,
)
from src.utils.io import write_json_atomic

run = load_codex_run_cost(Path("run-directory/result.json"))
report = summarize_codex_cost([run], ["verified-knowledge-id"])
write_json_atomic(Path("data/tennis_domain_corpus/pilot-v1/cost-curation.json"), report)
```

`invocation_count` は実際にCodexが起動した一意なrun数。`worker_elapsed_seconds` は各起動の所要秒数の合計で、並行作業でも実行ごとの秒数を足す。`input_tokens` はcache込み、`uncached_input_tokens` はcacheを差し引いた数。失敗時などに使用量の欠測があれば各runの理由と観測値を残し、該当する合計は `null` とする。

確認済みの知識IDは重複を除いて分母に使う。実測した請求額またはクレジット消費を `ObservedCost(amount=..., unit=..., evidence=...)` として `observed_cost` 引数に渡すと、同じ単位の `cost_per_knowledge_id` を記録する。金額の証拠または検証済みIDが揃うまでこの欄は `null` とし、計算できたtoken使用量を `tokens_per_knowledge_id` に残す。

```bash
.venv/bin/python -m pytest -n 0 tests/unit/tasks/event_vlm/domain_corpus tests/integration/tasks/event_vlm
```
