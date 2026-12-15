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
- `TrainingRow` には受入を決めた層と監査水準を明示する。`training.write_training_manifest(store, shard_names, assignments, audit_artifacts_sha256)` は保存したshardを読み、版全体の割付を検査して可視版のmanifestに記録する。`audit_artifacts_sha256` は監査証拠IDとSHA-256の対応。旧版の読解と行の意味は設計正本を参照する。 [版とschema](DESIGN.md#版とschema)

## 広い本文のpilot

最初に `CorpusStore(version, create=True)` で取得版を作る。以下のサブコマンドは、作業worktreeのルートで `.venv/bin/python -m scripts.analysis.wide_domain_corpus` に続けて指定する。各サブコマンドの引数は `--help` で確認できる。

`wikipedia` は日英の版別公式ダンプを参照し、索引と対応するバイト範囲を収集する。`--category-source tables` はカテゴリ表のリンクを使う。`--category-source articles` は題名条件で絞った記事のカテゴリを使い、対象と方式をmanifestに記録する。`pmc` はEurope PMCのCC BY検索枠とPMC OAI-PMHの本文を照合する。`--prior-inventory` と `--inventory-sha256` を同時に指定すると、保存済みの検索結果と本文のうち標本に含まれるものをハッシュ照合して再利用する。取得・保留の証拠は版の非公開 `acquisition/` に置く。

`population` は取得manifestのSHA-256、既存収集版と評価資産の入力設定、Qwen3.5-4Bのtokenizer cacheから章節の選別と原資料群の仮splitを作る。`population.json` に選別・照合・量の記録を保存する。本文と `pending` の学習候補は非公開版の同じstageに置く。章節の原文がXMLの場合はWikipediaとJATSの専用抽出を使う。

評価資産の設定には `meiji.match_directory` で試合ディレクトリを指定し、`meiji.teacher_files` に外部教師ファイルの一覧を指定する。`known_sft_evaluation` にはSFTの `manifest`、`manifest_sha256`、`sha256sums_sha256` が必要で、試合のval・testと固定SFTのval・testを両方照合する。

`draw --population <population.json> --sha256 <SHA-256> --stage comparison` で事前登録に使う固定標本を作る。対象群と標本を固定してから監査し、検証には受入候補を1節ずつ原資料に戻して照合する。 [#3275の監査計画](../../../../knowledge/runs/run-i3275-wide-text-pilot/audit-plan.md)

`review prepare` は、母集団と標本のSHA-256を照合して正判定・再判定用のpacketを作る。原文・差分と必要なOCRの原ページ画像は非公開版に残す。出力した `review-plan.json` のSHA-256を登録JSONの `review_plan_sha256` に保存してコミットする。`review run` はその登録、packet、プロンプトを照合し、共通ランナーで判定する。受入監査の登録には同じ母集団の比較結果の `comparison_result_sha256` も使う。判定は `judgments.json`、群別結果・費用・train量は `review-result.json` に保存する。承認には権利・来歴、評価隔離、split、不要な個人情報の全行での確認が要る。不要な個人情報の全件ゲートが未実装のため、標本監査が合格した場合の承認出力は明示のエラーで停止する。

## 出典付き教材とN版・M版

`scripts.analysis.curate_domain_corpus` には収集版名、収集manifestと選定の両SHA-256を渡す。計画JSONの固定値と実ファイルを照合し、欠落や不一致があれば停止する。標準抽出を再実行し、OCR済み資料は収集時の原文・正規化本文のSHA-256を照合する。定型行を取り除き、章節とsplitを `clean-manifest.json` に固定してからtrainの章節を領域別に渡す。

```bash
corpus_input=(
  --plan "$CORPUS_PLAN"
  --source-version "$CORPUS_SOURCE_VERSION"
  --selection-sha256 "$CORPUS_SELECTION_SHA256"
  --collection-manifest-sha256 "$CORPUS_COLLECTION_SHA256"
)
.venv/bin/python -m scripts.analysis.curate_domain_corpus prepare "${corpus_input[@]}"
.venv/bin/python -m scripts.analysis.curate_domain_corpus pilot "${corpus_input[@]}" --hub-cache "$TENNIS_VLM_HUB_CACHE"
.venv/bin/python -m scripts.analysis.curate_domain_corpus remaining "${corpus_input[@]}"
.venv/bin/python -m scripts.analysis.curate_domain_corpus release "${corpus_input[@]}" --hub-cache "$TENNIS_VLM_HUB_CACHE"
```

pilotとremainingは領域ごとに候補を作り、別のセッションで検査する。共通ランナーの `corpus_curation` を含む世代が必要。workerの作業ディレクトリへtrain packetと設計正本を置き、検査役にだけ候補を加える。読み取りをそのディレクトリとCLI・OSの動作に必要な範囲に限定する。Codex CLI 0.172.0の開発版ランナーで、内側の検査用ファイルの読み取りが成功し、外側の読み取りが拒否されることを実測した。この設定は過去の収録済みセッションには遡及しない。 [共通ランナー](../../../../.agents/ops/lib/README.md) · [Codexの権限設定](https://learn.chatgpt.com/docs/permissions)

pilotの除外率と知識ID当たりの使用量を計測してからremainingを起動する。並列起動前に計画JSONの `worker_reservations` を各起動分確保し、終了後に実測の累計で上限を再判定する。生成・検査の使用量には旧版の試行を含め、調整セッションの使用量は別に記録する。長時間処理はローカルジョブを使う。

収集版を差し替える場合は別の出力版で計画を固定する。`pilot_predecessor` と `review_predecessor` に版とclean manifestのSHA-256を指定すると、旧版の採用判断を固定済みの抽出SHA-256、原資料グループのsplit、現行版の出典と章節に照合する。採用した知識項目・教材文の由来に旧版のclean manifestと生成・審査の実行IDを保存する。照合ログ、審査結果、除外一覧と本文は所有者専用の `.private/<version>/` に保存する。

releaseは自然文の抜粋と合成の各文を引用節に結び、審査が `pass` の場合も競技・規則版・大会や研究の適用範囲を検査する。評価資料のGTと教師説明は8文字以上の完全一致を調べ、dev/testの本文はcleanと同じ言語別のn-gram基準で照合する。引用したtrainの節に由来する一致は許可し、その裏付けのない一致は除外に記録する。

出典から先に棚卸しする版では、計画の `source_inventory` を設定し、教材作成前に `inventory` を実行する。PDFの選定ページと前後を `pdftoppm` で描画し、ローカルのHTML・PDF原本と正規化本文を用いて、保留を含む全train章節を棚卸しする。既知の監査結果を使うときは `known_review` で版・裁定ファイル・SHA-256を指定する。該当箇所・条件と例外の種別・既知IDの対応を検査し、出典の条件・例外、未確認箇所と理由を `curation/retention-ledger.json` に固定する。抽出・知識・教材に関する全workerの実測と予約を、cache込み入力3,000万・cache除外入力300万・出力80万token、並列6件で管理する。

```bash
.venv/bin/python -m scripts.analysis.curate_domain_corpus inventory "${corpus_input[@]}"
# pilot と remaining の後、旧版の5 manifestを固定して再計測する場合
.venv/bin/python -m scripts.analysis.curate_domain_corpus baseline "${corpus_input[@]}" --baseline-pins "$BASELINE_PINS"
```

自然抜粋では出典の条件・例外が明示される行範囲を照合する。合成では引用文自身の正例と対比例を審査し、学習行には正例だけを集約する。研究結果は同じ研究の方法と実測結果に結ぶ。帰属・対象競技や方式を本文に含む用具や入門の説明は、規則を裁定する証拠と区別する。収集時に適格なlocatorのうち学習本文が引用した箇所を照合し、出典数の基準を割ったセルと欠落したlocatorを記録する。

残りの全件審査の予約が上限に収まらない場合は、`remaining --focused-review <出力tokenの見積予約> --parallel 1` で未審査バッチを再開できる。固定台帳に照合できる抜粋候補を示し、全章節と、判別に寄与する知識・教材の一部を審査する。確認対象から外れた知識・文は `unreviewed` で除外する。予約前と終了後に計画の共通上限を照合する。

既存版を再審査する場合は、別の版IDを指定し、計画の `revision` で元のmanifest、独立裁定、V4定義を固定する。`revise-author --revision-evidence <独立裁定の保存先>` が台帳の欠落と元版の採用教材を照合し、`revise-review` が各改稿と選定範囲を点検する。出典の本文と候補の両方からV4のポイント範囲・打球前の接地を示す。図表に依存する場合は選定済みlocator・原文SHA-256・利用根拠の照合が必要。研究本文の調査対象・試験条件と計測範囲、保留を支える観測を確認する。出力した各自然行のゲートと合成文の証拠は非公開の `curation/claim-audit.json` に置く。 [V4の採用条件](../../../../knowledge/runs/run-i2733-meiji-event-labels-v4/README.md)

再審査には今回の草稿と切り直し候補のlocatorを渡す。再審査記録に `revision` として第二の判定がある場合は、候補のID、文番号、採否、根拠を照合する。競合した候補は `conflicting_revision_review` で保留し、審査の原本とSHA-256を保存する。

棚卸しを使う新版は `TrainingRow` と `domain_corpus.training.v2` を使う。Nは全ゲートを通った自然抜粋のshardを参照し、Mは同じ自然shardと合成shardを参照する。合成の各文を独立した例とし、親の知識IDごとに数える。複数の知識IDを結ぶ例は各親系列で1件。初回は30系列まで、各系列は3例まで受け入れ、観測条件を変えた対比例を優先する。4 tokenizerで計数した合成比率は実測値を記録する。 [用途別の受入](DESIGN.md#用途別の受入)

`release-manifest.json` は層別受入の `training-manifest.json` と各版のmanifestをSHA-256で結ぶ。N・Mのmanifestにはshard、採用行・文の出典、保持した条件・例外のID、知識密度を記録する。台帳と参照する全shardを照合して保持率を再計算できる。費用上限で未審査のバッチが残った場合は、`release --exclude-unreviewed-batches` で該当草稿を `unreviewed` として除外する。 [固定tokenizerの準備](../vlm_inputs/README.md#environment)

初版の固定計画を再生する場合は `TrainingRowV1` と `domain_corpus.mixture.v1` を使い、当時の80対20の構成を再現する。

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
