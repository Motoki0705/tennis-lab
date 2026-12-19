# run成果物とライブラリの保守

[研究ライブラリ](../README.md)に残す成果物と削除記録の仕様、移行・検証で守る契約。各ノードの `artifacts` の書き方は [ノードのfrontmatter](format.md#ノードのfrontmatter) を参照する。

## run成果物の保存基準

この節の容量・種別の制約は **`runs/` に適用する**。文書ライブラリ、reports、Web UIには一律に適用しない。
Gitに残すものは、研究の考察・指標・設定・正確なコマンド・環境情報・再現スクリプト・小さな図。
通常ファイルは **256 KiB以下**、図（PNG・SVG・PDF）は **512 KiB以下**、run合計（削除記録を含む）は **2 MiB以下**。KiB=1,024 bytes、MiB=1,048,576 bytes。境界値ちょうどは許可する。
`runs/` の再現コマンド・`repro.sh`・`run.json`・patchは歴史的証拠なので、保存基準の変更やノード移動に伴って書き換えない。

- 予測配列（NPZ・NPY）、モデル重み、TensorBoard event、圧縮ファイル・ログ、動画・GIF・JPEG、プロファイルはサイズにかかわらず置かない。
- 許可するテキスト系の拡張子は `.py .sh .yaml .yml .json .csv .jsonl .txt .log .md .patch .cjs .state .job .ps1 .toml .js .mjs .html .css .ts`。上記の図以外の種別とsymlinkはエラー。新たな種別を扱うときは基準と検査器を明示的に改訂する。
- `kg_register.py` は再現bundleと小さな指標JSONだけをコピーする。予測配列はコピーせず元に残し、その旨を表示する。上限を超えるbundleはコピー前に拒否する。再現用patchも新規登録では通常上限に従う。
- 既存の大型パッチ34件と、初回整理後も合計上限を超える13 bundleは [固定例外](../run-storage-exceptions.json) にパス・SHA-256・理由を記録した。ファイル例外は内容、run例外は全相対パスと内容の集合を固定する。runのhashは、相対パス順に並べた `<ファイルSHA-256>  <run相対パス>\n` のUTF-8バイト列のSHA-256。追加・変更・不要になった例外は検査エラーで、登録処理が例外を広げることはない。
- 初回整理前からある別用途の `artifact-manifest.json` 1件（比較bundleの内容目録）は、同じ一覧の `legacy_manifests` でパスとhashを固定して原文を維持する。削除記録と混同せず、未登録の形式を自動的に許可しない。

### 削除した成果物の記録

2026-10-19の初回整理は、承認された基準で該当成果物を**保存先を作らず削除**した。記録は内容を復元するための保存先ではない。履歴からの除去後は現物を再取得できない。
各runの `artifact-manifest.json` が削除記録の正本。全ファイルが対象のrunも、この記録によりディレクトリを残す。

```json
{
  "schema_version": 1,
  "run_id": "run-example",
  "files": [
    {
      "path": "predictions/pred_test.npz",
      "size_bytes": 1234,
      "sha256": "<元ファイルのSHA-256、64桁小文字hex>",
      "reason": "raw-data-events-archives",
      "removed_from_commit": "<削除直前のHEAD、40桁commit SHA>"
    }
  ]
}
```

`path` はrunディレクトリからの元の相対パス。`removed_from_commit` は削除時に観測した**変更前のHEAD**を指す（記録を含むcommit自身は自己参照しない）。保存先のフィールドは作らない。
削除理由は `raw-data-events-archives` / `figure-over-512KiB` / `table-or-log-over-256KiB` / `file-over-256KiB` / `unsupported-file-type` / `run-over-2MiB`。
形式はversion 1だけを受け付け、未知の版・フィールド・重複パス・不正なhash・種別/容量と矛盾する理由・現物が残る記録を拒否する。
`files` の順序と既存項目は変更しない。後の削除は末尾に追記し、JSON Pointerを維持する。

削除したartifactは、元の参照を次のmappingに置き換える。本文リンクは `[元の説明（削除済み）](../../runs/run-example/artifact-manifest.json#/files/0)` とする。画像も削除記録への通常リンクに変える。研究内容・指標・過去の再現コマンドは変更しない。

```yaml
artifacts:
  run_dir: knowledge/runs/run-example
  predictions:
    status: deleted
    record: knowledge/runs/run-example/artifact-manifest.json#/files/0
```

全内容を削除したディレクトリへの参照は、`status: deleted` とmanifest全体の `record` に、元のrun相対ディレクトリを示す `path_prefix: predictions/` を加える。対応する削除記録が1件以上あり、そのディレクトリが残っていないことを検査する。

`--base-ref` では、新しい削除と記録の1対1対応、削除前のGit blobと記録のサイズ・SHA-256、変更前commitにそのblobがあること、既存記録の不変性も検査する。履歴書き換え後も、既存記録の検査に旧commitの取得を要求しない。

履歴から除くためのHEAD削除パス一覧は、検証した記録から機械的に取り出せる（標準出力はソート済みのrepo相対パスだけ）。

```bash
mkdir -p tmp
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_artifacts.py --removed-paths > tmp/knowledge-removed-paths.txt
```

この一覧は記録済みのHEAD削除分だけを表す。過去の履歴にだけ存在した対象パスは、履歴整理の実施時に別途調査する。履歴書き換えとforce pushはHEAD整理とは別工程で行う。

### 成果物参照の検査

検査器はrun配下へのartifact・本文リンク・本文の `knowledge/runs/...` 参照と、削除記録のJSON Pointerを検査する。ローカルの `log`・`output_dir`・checkpoint等はCIでの存在を要求しない。
歴史的bundle内部の入出力参照は変更せず、実行scriptの可用性は `kg_repro_paths.py` が検査する。

### 履歴書き換え後のcommit参照

`kg_remap_commits.py` はfilter-repoの `commit-map` から、追跡中のテキストにある完全SHAと文脈を確認できる7桁以上の短縮SHAの更新案を作る。新SHAはbranch・tag・remote-tracking branchから到達可能なものに限る。新しいcheckoutで実行し、差分を通常のcommit/PRとして適用する。履歴自体や外部サービスは変更しない。

短縮SHAの文脈にはcommit/revision等の項目、引用・Markdown強調で囲んだ英字を含むhex文字列、`Recorded from …`、このrepoのcommit/tree/blob/compareへのリンク（表示部分を含む）を使う。日本語に隣接したSHAも検出する。commitの文脈がない数字だけの引用や浮動小数点数、ファイル名・実行IDに埋め込まれた短縮形は自動更新せず、監査時に実際のcommit参照か確認する。

```bash
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_remap_commits.py \
  --repo "$PWD" --commit-map /path/to/commit-map --report /path/outside/checkout/remap.json \
  --refresh-run-exceptions
```

既定はdry-run。追跡ファイルに既存変更があるcheckoutへの `--write` は拒否する。未解決があると終了値2を返し、`--write` でも書き込まない。短縮形が複数の旧commitに一致する場合・消滅したcommitは自動適用しない。mapにない参照や公開refから到達不能な新commitを報告し、そのまま残すことを確認した場合だけ `--allow-unresolved --write` を使う。SHAだけから別実装への対応を推測しない。第三者repoのURL、パッチ（保存済みの `range-diff.txt` を含む）、削除manifestと内容hashは保持する。

`--refresh-run-exceptions` は既存runの固定hashを先に照合し、参照変更を受けたrunのhashだけを再計算する。例外パスやファイルの集合は増やさず、パッチと削除記録も変更しない。更新後はノード・summaryの差分を確認してskillの完了手順と `kg_repro_paths.py` を実行する。`--text-dir /path/to/exported-markdown` ではissue本文やmodel cardのローカルコピーに同じ更新案を作れる。外部への投稿は別工程で行う。

公開した対応表と旧SHAの説明を保つため、`docs/history-rewrite/` は再実行時の置換対象から除外する。

## 移行・検証

### 旧形式からの移行

既存のflat形式は `kg_migrate.py`（dry-run、適用は `--write`）で移行した。不明な分類は `--task-map <JSON>` で明示する。混在状態はエラー、移行済みの再実行は無変更。保守対象Markdownの相対リンクを移動先に合わせて更新する。初回移行後もID、metrics、config、graph関係、再現bundleの内容を保持する。

既存200ノードの初回移行では実験日→ID順で採番。日付不明のノードはGit追加日を使用し `date_source: git_added` を記録した。判明しているものは `experiment_date`。同日内の実際の実行順は復元できないためIDで決定した。初回の `recorded_at` はこの移行時のソート基準日。

### 検証

```bash
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_validate.py --check-summary
```

`--base-ref` を付けない検証は、ブランチの変更に対する検査（番号・identity、削除記録、追加ノード、summary照合）を実行せず、その旨を表示する。

`--check-summary` は [summaryの本文と文字数](format.md#summaryと履歴) に加え、`summary.md`、`README.md`、`docs/` 以下、`reports/` 以下、`reading_library/` 以下、`research/` 以下の Markdown の相対リンク先の存在を検査する。凍結した `history/` はライブラリ内に向けたリンクだけを検査する。

PRの番号衝突・既存identityの変更は、マージ先commitを比較元として追加検証する。既存IDのtask / sequence / recorded_at変更、counterの削除・縮小、新規IDによる予約済み番号の再利用をエラーにする。追加したノードについては、廃止したトピックへの登録とartifactsのホームディレクトリ絶対パスをエラー、issue未記録のrunをWARNにする。比較元は、ライブラリを含むGit checkoutの履歴から読む。比較元が初回移行前のflat形式なら番号履歴の比較は適用しない。参照先はローカルにfetchしておく。

```bash
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_validate.py --check-summary --base-ref origin/main
```

CI `Knowledge library` は関連ファイル（標準pipelineのconfigと `LICENSES.md` を含む）のPR・main push・手動実行で動く。上記検証、CPUのみのstorage/登録/曲線テスト、SKILLの例を実行して成果物を検証するテスト、Web UIのlint/test/build/E2Eを行う。PRはbase commit、main pushは直前commitと比較する。手動実行は現在の構造を検証する。

ERRORは修正必須。WARNは追加したrunのissue未記録だけで、任意の追跡情報の不足としてCI失敗にしない。科学的な妥当性・実験間の公平性・本文と数値の意味的一致は機械検証の範囲外。

### 再現スクリプトの参照

run bundleの`repro.sh`は、checkoutするcommitで追跡されたファイル、bundleに保存したファイル（`$SCRIPT_DIR/...`）、
保存した`uncommitted.patch`が追加するファイルだけをscriptとして参照する（`*.py`/`*.sh`/`*.yaml`、`-m` module、`PYTHONPATH`）。
旧親CLIの計測 #2931 は `REV` との差分、#2933 は `candidate` と HEAD の一致を実行前に確認する。
この5件は [検査器の MEASURED_SOURCES](../../.agents/skills/knowledge-control/scripts/kg_repro_paths.py) で
保存場所・`repro.sh` のSHA-256・参照先が一致する6参照だけを測定commitと照合する。
本文を変更した場合や別のrunでは通常どおり、明示的なcheckout先、指定がなければ現在のHEADで照合する。
検査器が認識する外部CLI moduleは、そのcheckout commitの`uv.lock`に固定されている場合に限り利用できる。
CLIへ渡すtest等のscript参照は、引き続き上記の保存先で検証する。
`/tmp`や`outputs/`のscript、repo外でbuildした拡張は、bundleへ保存するかrepro.sh内でbuildする。
native拡張だけの外部`PYTHONPATH`は、`native-imports.json`のversion 1で、
`imports: [{directory: 絶対path, rebuild: bundle内のshell script名, files: {名前.so: {sha256: 内容hash, bytes: byte数}}}]`
を記録できる。`repro.sh`はoriginal training commandより前に`bash "$SCRIPT_DIR/<rebuild>"`を呼び、
そのscriptのbuild元は測定commit・保存patch・bundleのいずれかから再現できなければならない。
Pythonソース、未呼出しのrecipe、別の外部`PYTHONPATH`を必要とするrecipeは拒否する。
CIはinventoryとbuild元を検査し、GPU binaryの再buildや内容一致は実行環境で確認する。
元の測定コマンド・run.json・patchは変更せず、準備段の追加と観測したbinaryの記録を区別する。

```bash
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_repro_paths.py
```
