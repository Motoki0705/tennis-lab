# 試合データの配置切替

対象・容量・参照・人手作業の照合は [適用前の一覧](inventory.md) にまとめました。両段のdry-run、人物pose固定bundleと対象外のハードリンク名の計測出力も残しています。 [適用前の計測出力](dry-run.txt)

## 2026-12-08 の実行結果

親が人間の確認を得て、第1段と保管ディスクのミラーを実行しました。作業ディスクの `match_001` は、第1段の前後で `match_manifest verify` に成功し、どちらも69クリップ、36,605ファイル、目録のSHA-256は `da5fda32774e7668c3976230e737b2911572c994a5a331704d1383529cc6bf6d` でした。ファイル数は #3927 が `evaluation/independent_ball_events/` に独立採点6本を追加した後の値です。

- 第1段のdry-runは保存した出力と同じ対象を列挙し、`stage1 --apply` は終了値0でした。保管側の `archive/tennis-recordings/` に移した7件のファイル数は、出力順に21、1、1、592、1、7、58で、移設前と一致しました。作業側の旧参照リンク7本と両ディスクの旧別名ツリーを解除し、`point_outcome_gt` の57ファイル（割当量962,433,024バイト）と旧案内文1件を削除しました。新設定での `storage-tier scan` は終了値0でした。 [保存した第1段の出力](dry-run.txt)
- 保管側の497ファイルと旧分類の保管レコードを `archive/match_001-before-resident/` に保全し、`index`、`mirror` の順に実行しました。保管側の `match_manifest verify` は作業側と同じ69クリップ・36,605ファイル・目録のSHA-256で成功しました。両ディスクの `SHA256SUMS` は `cmp` で一致し、`storage-tier verify` は終了値0でした。インストール済みの実行環境での `storage-tier scan` は、`match_001` を `resident` として両ディスクで検出しました。
- #3927 の統合後に第2段をdry-runし、旧配置の参照は0件でした。作業側の836ファイルで352,583,680バイト、保管側の188,319ファイルで171,393,236,992バイトの回収見込みです。第2段の適用と `archive/match_001-before-resident/` の削除は、人間の確認後に親が行います。

[親の実行報告](../../../.agents/logs/parents/parent-3780/activity-eba37e9836cf48a997b4396d15744077/event-d919e6ebed6e40a9bbf433962277375c.json)

## dry-run

保存した計測を再現するには、第1段適用前のデータ配置とソースを使います。ソースのcheckoutのルートから実行します。`TENNIS_DATA_MOUNT` はE相当のマウントポイントです。`RECORD_CHECKOUT` はこの記録のファイルがあるcheckoutで、同じcheckoutの場合は `$PWD` を使います。

```bash
bundle="$RECORD_CHECKOUT/knowledge/runs/run-i3785-match-storage-cutover"
bash "$bundle/repro.sh" "$TENNIS_DATA_MOUNT"
```

再現コマンドは第1段と第2段を列挙します。第2段の欄に旧参照が表示された状態でも、削除対象・予定容量・空ディレクトリを確認できます。適用時には同じ検査で停止します。移設先はEのcheckout相当パス直下の `archive/tennis-recordings/` です。Eの既存inodeを同じマウント内で改名し、作業側の別名だけを解除します。

次のテストはタイマーの応答を代用し、試合と旧配置のfixtureを一時ディレクトリに作ります。ファイル名と目録を保ったままD/Eいずれかの試合内容を変更すると、適用が旧配置の解除・削除前に停止することを確かめます。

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

#3927 のマージ後、対象を人間が確認してから親が実行します。`READER_CUTOVER_SHA` には実装PR #3936 の統合コミット `9248e23b734f8eef8f731fcf99a44b3446fadb73` を指定します。保管側の完全なミラーとD/Eの `match_manifest verify` を揃え、旧参照の検査を行います。確認した対象一覧だけを削除します。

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
