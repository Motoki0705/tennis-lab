# 試合データの配置切替

対象とディスク容量、参照経路、人手作業の照合結果は [一覧](inventory.md) にまとめました。適用は親が行います。記録の計測は、両段の dry-run、人物poseの固定bundle読込、対象外のハードリンク名との照合です。 [計測出力](dry-run.txt)

## dry-run

実データを含むローカル環境の、ソースがあるcheckoutのルートから実行します。`TENNIS_DATA_MOUNT` はE相当のマウントポイントです。`RECORD_CHECKOUT` はこの記録のファイルがあるcheckoutで、同じcheckoutの場合は `$PWD` を使います。

```bash
bundle="$RECORD_CHECKOUT/knowledge/runs/run-i3785-match-storage-cutover"
bash "$bundle/repro.sh" "$TENNIS_DATA_MOUNT"
```

再現コマンドは第1段と第2段を列挙します。第2段の欄に旧参照が表示された状態でも、削除対象・予定容量・空ディレクトリを確認できます。適用時には同じ検査で停止します。移設先はEのcheckout相当パス直下の `archive/tennis-recordings/` です。Eの既存inodeを同じマウント内で改名し、作業側の別名だけを解除します。

次のテストはタイマーの応答を代用し、試合と旧配置のfixtureを一時ディレクトリに作ります。ファイル名と目録を保ったままD/Eいずれかの試合内容を変更すると、適用が旧配置の解除・削除前に停止することを確かめます。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/.agents/ops" \
  .venv/bin/python -m pytest -n 0 -c pyproject.toml "$bundle/test_cutover.py"
```

## #3932 のマージ前に日次cycleを停止

親は日次cycleを実行するホストとユーザーで、#3932 のマージと新設定への切り替えに先立って、旧データの利用と手動cycleを止めます。まず `systemctl --user is-enabled tennis-lab-storage-tier.timer` で現在の有効化状態を控えます。次のブロックでタイマーを無効化します。実行中のcycleがあれば完了を待ち、状態確認をやり直します。

```bash
(
  set -euo pipefail
  systemctl --user disable --now tennis-lab-storage-tier.timer
  test "$(systemctl --user show --property=ActiveState --value tennis-lab-storage-tier.timer)" = inactive
  test "$(systemctl --user show --property=ActiveState --value tennis-lab-storage-tier.service)" = inactive
)
```

ブロックの成功後に #3932 をマージし、日次cycleが使うcheckoutへ新設定を反映します。新設定で旧リンクが残っている間はscanが停止し、旧リンクの解除後も保管側の旧 `dataset` レコードを再索引する必要があります。タイマーはミラーの検証完了まで無効のままにします。

## 第1段と保管ディスクのミラー

新設定を反映したcheckoutのルートから、親がDの試合の完全性と対象一覧を確かめて実行します。

```bash
export PYTHONPATH="$PWD:$PWD/.agents/ops"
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

第1段の後に、Eの497ファイルと旧 `dataset` 保管レコードをE内で保全します。下記のコピーは実体をハードリンクで保持するため、ミラー交換後も元の497ファイルの内容が保全先に残ります。ハードリンクを作ると古いレコードのメタデータが変わります。保全後、新設定でEを再索引すると分類が `resident` になります。続けて同じ設定で `mirror` を使うと、EにDと同じ内容の完全な試合が公開されます。媒体や再構成の書き込み先はEです。標準ツールは作業側の `.storage-tier/` に排他と操作記録を置きます。

次のブロックは第1段と新設定でのscanが成功した後、Eの空き容量を確認して実行します。

```bash
(
  set -euo pipefail
  mountpoint -q -- "$mount"
  test "$(realpath -e -- "$mirror/archive")" = "$mirror/archive"
  test "$(realpath -e -- "$mirror/$match")" = "$mirror/$match"
  test "$(find -P "$mirror/$match" -type f -printf '.\n' | wc -l)" -eq 497
  test -z "$(find -P "$mirror/$match" -type l -print -quit)"
  test "$(stat -c '%d' "$mirror/archive")" = "$(stat -c '%d' "$mirror/$match")"
  backup="$mirror/archive/match_001-before-resident"
  mkdir -- "$backup"
  cp -alT -- "$mirror/$match" "$backup/files"
  test "$(find -P "$backup/files" -type f -printf '.\n' | wc -l)" -eq 497
  key=$(printf '%s' "$match" | sha256sum | cut -d ' ' -f 1)
  cp -- "$mirror/.storage-tier/manifests/$key.json" "$backup/dataset-storage-record.json"

  tl --dev "$PWD" storage-tier index "$match"
  tl --dev "$PWD" storage-tier mirror "$match"
  .venv/bin/python -m src.tennis_scene.match_manifest verify "$mirror/$match"
  cmp -- "$repo/$match/SHA256SUMS" "$mirror/$match/SHA256SUMS"
  tl --dev "$PWD" storage-tier verify "$match"
)
```

`index` はEの部分コピーを `resident` として登録します。`mirror` と両方の検証が成功した後、停止時に有効だった日次タイマーを `systemctl --user enable --now tennis-lab-storage-tier.timer` で再開します。途中で止まった場合はタイマーの停止を保ち、保全先の497ファイルと標準ツールの状態を確認して、最後に成功した手順に続けます。

## 第2段

#3927 のマージ後に親が実行します。`READER_CUTOVER_SHA` はその実装の統合コミットの完全SHAです。保管側の完全なミラーとD/Eの `match_manifest verify` を揃え、旧参照の検査を行います。確認した対象一覧だけを削除します。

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
