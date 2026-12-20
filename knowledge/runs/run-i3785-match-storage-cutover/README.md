# 試合データの配置切替

対象・容量・参照・人手作業の照合は [適用前の一覧](inventory.md) にまとめました。両段のdry-run、人物pose固定bundleと対象外のハードリンク名の計測出力も残しています。 [適用前の計測出力](dry-run.txt)

## 2026-12-08 の実行結果

親が人間の確認を得て、第1段と保管ディスクのミラーを実行しました。作業ディスクの `match_001` は、第1段の前後で `match_manifest verify` に成功し、どちらも69クリップ、36,605ファイル、目録のSHA-256は `da5fda32774e7668c3976230e737b2911572c994a5a331704d1383529cc6bf6d` でした。ファイル数は #3927 が `evaluation/independent_ball_events/` に独立採点6本を追加した後の値です。

- 第1段のdry-runは保存した出力と同じ対象を列挙し、`stage1 --apply` は終了値0でした。保管側の `archive/tennis-recordings/` に移した7件のファイル数は、出力順に21、1、1、592、1、7、58で、移設前と一致しました。作業側の旧参照リンク7本と両ディスクの旧別名ツリーを解除し、`point_outcome_gt` の57ファイル（割当量962,433,024バイト）と旧案内文1件を削除しました。新設定での `storage-tier scan` は終了値0でした。 [保存した第1段の出力](dry-run.txt)
- 保管側の497ファイルと旧分類の保管レコードを `archive/match_001-before-resident/` に保全し、`index`、`mirror` の順に実行しました。保管側の `match_manifest verify` は作業側と同じ69クリップ・36,605ファイル・目録のSHA-256で成功しました。両ディスクの `SHA256SUMS` は `cmp` で一致し、`storage-tier verify` は終了値0でした。インストール済みの実行環境での `storage-tier scan` は、`match_001` を `resident` として両ディスクで検出しました。

[第1段の実行報告](https://github.com/Motoki0705/tennis-lab/blob/72c44002a/.agents/logs/parents/parent-3780/activity-eba37e9836cf48a997b4396d15744077/event-d919e6ebed6e40a9bbf433962277375c.json)

## 2026-12-08 の第2段の実行結果

親は対象一覧と容量を提示して人間の承認を得ました。適用直前のdry-runは記録と同じ対象を列挙し、回収見込みはDの836ファイルで352,583,680バイト、Eの188,319ファイルで171,393,236,992バイトでした。旧読取経路は0件で、旧配置に開かれたファイルが無いことを確認し、日次タイマーを `stop` で止めました。

1. `stage2 --apply --reader-cutover 9248e23b734f8eef8f731fcf99a44b3446fadb73` はD/Eの全件検証を通過しました。Dの旧リンク1本、836ファイル、空ディレクトリ3件を除去し、Eの `raw/meiji_4cam`、`dataset`、`projects.json` と隠し中間版4件の計78,547ファイルを削除したあと、`[Errno 13] Permission denied: 'manifest.json'` を出して終了値1で停止しました。
2. Eの `multiview-player-evaluation-v1`、`multiview-v1`、`multiview-v2` に `dr-xr-xr-x` のディレクトリがあり、対象全体で所有者書き込み権限の無いディレクトリは2,791件でした。当時のdry-runと適用前の検査でこの状態を検出できず、`shutil.rmtree` が中のファイルを外せませんでした。
3. 親は残りが固定リストの8ディレクトリだけで、同じファイルシステム上の実ディレクトリであることと、各ファイル数を照合しました。所有者書き込みビットの無いディレクトリにだけビットを足し、共有ファイルのモードを保ったまま109,772ファイルを含む8件を削除しました。空になった `benchmarks`、`meiji_4cam`、`raw`、`processed` も除去しました。 [手動続行の照合手順](#部分終了からの手動続行)
4. 両ディスクの `data/tennis_multiview/` 直下は `matches` だけになりました。D/Eで `match_manifest verify` が成功し、どちらも69クリップ・36,605ファイル、目録のSHA-256は `da5fda32774e7668c3976230e737b2911572c994a5a331704d1383529cc6bf6d` でした。`SHA256SUMS` は `cmp` で一致し、インストール済みの環境の `storage-tier scan` は `match_001` が `resident` で両ディスクにあると報告しました。日次タイマーは `start` で再開しました。
5. Eの `archive/match_001-before-resident/`（497ファイルと保管レコード1件、37,295,053,725バイト）は、497ファイルすべてが完全なコピーに同じ相対パス・同じサイズで存在することを照合して削除しました。`archive/` に残ったのは `tennis-recordings` だけです。

この目録のSHA-256は第2段の時点の値で、親がその後に子 #3992 の変換を `match_001` に適用したため現在の値は変わっています。 [第2段の実行報告](https://github.com/Motoki0705/tennis-lab/blob/72c44002a/.agents/logs/parents/parent-3780/activity-dbe81aa9611647ff9108c9b60a165a97/event-cff71e1982044dcbbbc3666733ee8d07.json)

## dry-run

実データでは両段の旧配置の対象がすでに無いため、保存したdry-runを再現するには適用前のデータ配置とソースが必要です。修正版が出す所有者書き込みビットの集計は一時ディレクトリのテストで再現できます。適用前の環境ではソースのcheckoutのルートから実行します。`TENNIS_DATA_MOUNT` はE相当のマウントポイントです。`RECORD_CHECKOUT` はこの記録のファイルがあるcheckoutで、同じcheckoutの場合は `$PWD` を使います。

```bash
bundle="$RECORD_CHECKOUT/knowledge/runs/run-i3785-match-storage-cutover"
bash "$bundle/repro.sh" "$TENNIS_DATA_MOUNT"
```

再現コマンドは第1段と第2段を列挙します。第2段の欄に旧参照が表示された状態でも、削除対象・予定容量・空ディレクトリを確認できます。適用時には同じ検査で停止します。移設先はEのcheckout相当パス直下の `archive/tennis-recordings/` です。Eの既存inodeを同じマウント内で改名し、作業側の別名だけを解除します。

次のテストは試合と旧配置を一時ディレクトリに作り、タイマーの応答を代用します。D/Eいずれかの試合内容を変えた場合の適用拒否、読み取り専用ディレクトリのdry-run集計と削除、別の場所にハードリンクで残る試合ファイルのモードを確かめます。

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/.agents/ops"
.venv/bin/python -m pytest -n 0 -c pyproject.toml "$bundle/test_cutover.py"
```

## #3932 のマージ前に日次cycleを停止

実際には正式レビューの進行で #3932 が先に自動マージされ、親はその後にタイマーを停止しました。次の起動時刻より前に第1段とミラーを終えたため、新設定で日次cycleが失敗することはありませんでした。 [#3932 の統合コミット](https://github.com/Motoki0705/tennis-lab/commit/7df1990bceae593db56f724dded05e759b6ac09a)

以前の手順では `disable --now` が登録済みの定義へのリンクを外しました。定義が消えたため、旧ブロックはタイマーの `inactive` 確認でデータを変更する前に停止しました。親はタイマーが `active` でなく、サービスが `inactive` で日次cycleのプロセスも無いことを確認して適用し、再開時は `systemctl --user enable --now` にリポジトリ内の定義ファイルのパスを渡しました。

一時停止には `stop` と `start` を使います。この組み合わせなら、定義へのリンクと有効化設定を保ったまま、同じ単位名で再開できます。親はマージと新設定の反映に先立って、日次cycleを実行するユーザーで `systemctl --user is-active tennis-lab-storage-tier.timer` の結果を控え、旧データの利用と手動cycleを止めます。実行中のcycleがあれば完了を待ち、状態確認をやり直します。

```bash
(
  set -euo pipefail
  systemctl --user stop tennis-lab-storage-tier.timer
  test "$(systemctl --user show --property=ActiveState --value tennis-lab-storage-tier.timer)" = inactive
  test "$(systemctl --user show --property=ActiveState --value tennis-lab-storage-tier.service)" = inactive
)
```

ブロックの成功後にマージし、日次cycleが使うcheckoutへ新設定を反映します。旧リンクの解除後、保管側の旧 `dataset` レコードを再索引します。ミラーの検証完了まではユーザーのsystemdを稼働させたままタイマーの停止を保ちます。

## 第1段と保管ディスクのミラー

新設定を反映したcheckoutのルートから、親がDの試合の完全性と対象一覧を確かめて実行します。

```bash
export PYTHONPATH="$PWD:$PWD/.agents/ops"
bundle="$RECORD_CHECKOUT/knowledge/runs/run-i3785-match-storage-cutover"
repo=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
mount=$(realpath -e -- "$TENNIS_DATA_MOUNT")
mirror="$mount$repo"
match=data/tennis_multiview/matches/match_001
(
  set -euo pipefail
  test "$(systemctl --user show --property=ActiveState --value tennis-lab-storage-tier.timer)" = inactive
  test "$(systemctl --user show --property=ActiveState --value tennis-lab-storage-tier.service)" = inactive
  .venv/bin/python -m src.tennis_scene.match_manifest verify "$repo/$match"
  .venv/bin/python "$bundle/cutover.py" stage1 --mirror-mount "$mount"
  .venv/bin/python "$bundle/cutover.py" stage1 --mirror-mount "$mount" --apply
  tl --dev "$PWD" storage-tier scan
)
```

第1段の後に、Eの既存ファイルと旧 `dataset` 保管レコードをE内で保全します。ハードリンクで保全するため、ミラー交換後も元の内容が保全先に残ります。ハードリンクを作ると古いレコードのメタデータが変わります。保全後、新設定でEを再索引すると分類が `resident` になります。続けて同じ設定で `mirror` を使うと、EにDと同じ内容の完全な試合が公開されます。媒体や再構成の書き込み先はEです。標準ツールは作業側の `.storage-tier/` に排他と操作記録を置きます。

次のブロックは第1段と新設定でのscanが成功した後、Eの空き容量を確認して実行します。

```bash
(
  set -euo pipefail
  test "$(systemctl --user show --property=ActiveState --value tennis-lab-storage-tier.timer)" = inactive
  test "$(systemctl --user show --property=ActiveState --value tennis-lab-storage-tier.service)" = inactive
  mountpoint -q -- "$mount"
  test "$(realpath -e -- "$mirror/archive")" = "$mirror/archive"
  test "$(realpath -e -- "$mirror/$match")" = "$mirror/$match"
  partial_files=$(find -P "$mirror/$match" -type f -printf '.\n' | wc -l)
  test "$partial_files" -gt 0
  test -z "$(find -P "$mirror/$match" -type l -print -quit)"
  test "$(stat -c '%d' "$mirror/archive")" = "$(stat -c '%d' "$mirror/$match")"
  backup="$mirror/archive/match_001-before-resident"
  mkdir -- "$backup"
  cp -alT -- "$mirror/$match" "$backup/files"
  test "$(find -P "$backup/files" -type f -printf '.\n' | wc -l)" -eq "$partial_files"
  key=$(printf '%s' "$match" | sha256sum | cut -d ' ' -f 1)
  cp -- "$mirror/.storage-tier/manifests/$key.json" "$backup/dataset-storage-record.json"

  tl --dev "$PWD" storage-tier index "$match"
  tl --dev "$PWD" storage-tier mirror "$match"
  .venv/bin/python -m src.tennis_scene.match_manifest verify "$mirror/$match"
  cmp -- "$repo/$match/SHA256SUMS" "$mirror/$match/SHA256SUMS"
  tl --dev "$PWD" storage-tier verify "$match"
)
```

`index` はEの部分コピーを `resident` として登録します。`mirror` と両方の検証が成功した後、停止前に稼働していたタイマーを `systemctl --user start tennis-lab-storage-tier.timer` で再開します。途中で止まった場合はタイマーの停止を保ち、保全先と標準ツールの状態を確認して、最後に成功した手順に続けます。

## 第2段

以下は適用前の配置で、人間が対象を確認したあとに親が行う手順です。`READER_CUTOVER_SHA` には #3927 の実装PR #3936 の統合コミット `9248e23b734f8eef8f731fcf99a44b3446fadb73` を指定します。日次タイマーを `stop` で止め、サービスが終了し、旧配置に開かれたファイルが無いことを確かめます。

```bash
(
  set -euo pipefail
  .venv/bin/python "$bundle/cutover.py" stage2 --mirror-mount "$mount"
  .venv/bin/python "$bundle/cutover.py" check-readers
  .venv/bin/python "$bundle/cutover.py" stage2 --mirror-mount "$mount" \
    --reader-cutover "$READER_CUTOVER_SHA" --apply
)
```

適用時は旧参照が無いこと、統合コミットを取り込んでいること、旧配置が一覧で閉じていることを検査します。`--apply` は最初の解除・削除の前にD/E両方の `verify_match_manifest` で実ファイルをSHA-256検証し、両方の `SHA256SUMS` が一致した場合に進みます。試合の共有ロックは適用の終了まで保持します。第2段の削除候補と空ディレクトリはスクリプト内の固定リストです。対象範囲は `data/tennis_multiview/` の旧 `raw/` と `processed/` です。`matches/` と `archive/` は検証・保管に使います。

修正版のdry-runは `dirs_without_owner_write` に、削除対象ごとに所有者書き込みビットの無いディレクトリ数を表示します。`--apply` は同一マウント上の実体を確認し、削除対象のディレクトリに限り `u+w` を足します。ファイルをハードリンクで共有する保存先には元のファイルモードが残ります。

第2段の適用後は、D/Eで `matches/` だけが直下にあり、両ディスクで同じ試合に対して全件SHA-256検証が通ることを確かめます。

```bash
(
  set -euo pipefail
  for base in "$repo" "$mirror"; do
    test "$(find -P "$base/data/tennis_multiview" -mindepth 1 -maxdepth 1 -printf '%f\n')" = matches
    .venv/bin/python -m src.tennis_scene.match_manifest verify "$base/$match"
  done
  tl storage-tier scan
)
```

検証とscanが成功したあと、稼働していた日次タイマーを `systemctl --user start tennis-lab-storage-tier.timer` で再開します。

### 部分終了からの手動続行

スクリプトは開始時の全対象と件数を検査します。部分終了後は、固定リストにある削除済みの対象が欠けるか件数が変わるため、再実行すると停止します。完了済みの操作を記録する仕組みが無く、対象が欠けた理由を判定できないため、残存分は親が照合して手で続行します。

1. 日次タイマーと旧配置の利用の停止を保ち、残存一覧を人間が承認した対象と照合します。旧読取経路の検査、統合コミットの祖先関係、D/Eの全件SHA-256検証とチェックサム一覧の一致も確かめます。
2. 各残存対象を固定リストと照合し、ファイル数、同一マウントの実ディレクトリ、一覧外の項目が無いことを確かめます。当日はDを完了済みと確認し、Eの `data/tennis_multiview/processed/meiji_4cam/benchmarks/` に以下の8件が残っていました。部分的に欠けた対象や一覧外の項目があれば、残りの一覧を作り直して人間に確認します。
3. 照合した各対象の中で、所有者書き込みビットの無い実ディレクトリにだけ `u+w` を足してから、その対象を削除します。ファイルは元の権限のままリンク名だけを外します。空になった親ディレクトリは `benchmarks`、`meiji_4cam`、`raw`、`processed` の順に `rmdir` し、第2段の適用後検査へ進みます。

| 当日の残存ディレクトリ | ファイル数 |
|---|---:|
| `multiview-player-evaluation-v1` | 67 |
| `multiview-v1` | 16,616 |
| `multiview-v2` | 16,443 |
| `multiview-v3` | 18,927 |
| `multiview-v4` | 21,342 |
| `multiview-v5` | 21,413 |
| `multiview-v6` | 14,959 |
| `multiview-v6-identity` | 5 |
| 合計 | 109,772 |
