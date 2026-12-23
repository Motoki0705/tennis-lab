# CLIの詳細と復旧

日常の操作は [SKILL.md](../SKILL.md#よく使う操作) にある。ここには、整理、一括照合、接続設定、復旧を書く。
引数の一覧は `drive.py <コマンド> --help` で確かめる。

## 接続設定

| 項目 | 指定する順序 |
|---|---|
| rcloneの認証設定 | `--rclone-config` → `RCLONE_CONFIG` → `~/.config/tennis-lab/rclone-drive.conf` |
| 保存先のroot | `--remote-root` → `TENNIS_LAB_DRIVE_REMOTE` → `gdrive:tennis_lab` |
| rcloneの実行ファイル | `--rclone-bin` → `RCLONE_BIN` → `rclone` |

選んだ設定ファイルがなければ失敗し、次の候補へは進まない。rclone自体の既定設定
（`~/.config/rclone/rclone.conf`）は使わない。使った設定のpathは、結果JSONの `rclone_config` に入る。
これらのオプションは、コマンド名の前後どちらにも書ける。

`--timeout-seconds` は、rclone 1回あたりの上限（既定3600秒）。数十GBを1回で転送するときは延ばす。

## 整理と記録

```bash
.agents/skills/tennis-drive/scripts/drive.py inspect data/example-v1
.agents/skills/tennis-drive/scripts/drive.py inspect data/example-v1 --metadata-only
.agents/skills/tennis-drive/scripts/drive.py quota
.agents/skills/tennis-drive/scripts/drive.py inventory outputs/task --output /tmp/task-inventory.json

.agents/skills/tennis-drive/scripts/drive.py mkdir staging/candidate
.agents/skills/tennis-drive/scripts/drive.py copy staging/candidate data/example-v2 --dry-run
.agents/skills/tennis-drive/scripts/drive.py move staging/draft staging/renamed --expected-id VERIFIED_ID
.agents/skills/tennis-drive/scripts/drive.py trash staging/obsolete --recursive --expected-id VERIFIED_ID
```

- `inspect` はIDと更新日時に加え、ファイルならhash、フォルダなら合計サイズを返す。`--metadata-only` は合計を省く。
- `quota` はアカウント全体の容量で、他のサービスとゴミ箱を含む。特定のフォルダの容量は `inspect` で調べる。
- `inventory` は、下の全項目のID・hash・日時を新しいファイルへ記録する。整理の前に残す。既存の記録は上書きしない。
- `copy` / `move` はDrive内で行い、内容を照合する。既存の場所への上書き・結合はしない。改名も `move`。
- `trash` はフォルダに `--recursive` が要る。ゴミ箱の中身も容量を使うので、容量の解放とは報告しない。
- `download` / `upload` / `copy` / `move` / `mkdir` / `trash` は、`--dry-run` で実行内容だけを確認できる。
- `verify --download` は、Driveがhashを返さないファイルだけを読み込んで照合する。

## 閉じたdirectoryの一括取得・照合

`download-tree` は、書込みが終わったフォルダを、期待する全ファイルのSHA-256と照合して取得する。
取得する版を登録したrepo commitを `trusted_commit` に指定し、repo rootで実行する。
期待値の登録とsidecarの形式は [Driveの管理方針](storage-policy.md#一括取得の期待manifest) を参照する。

```bash
(
  set -eu
  trusted_commit='<承認済みcommitの完全SHA>'
  drive_unit=ckpt/tennis_scene/standard-v1
  drive_pins=$(mktemp)
  trap 'rm -f -- "$drive_pins"' EXIT
  git show "${trusted_commit}:.agents/skills/tennis-drive/references/manifest-pins.json" > "$drive_pins"
  .agents/skills/tennis-drive/scripts/drive.py download-tree \
    "$drive_unit" ./recovered/standard-v1 \
    --manifest-pins "$drive_pins" --progress-file ./download-progress.json
)
```

一覧に対象のpathがない場合や、sidecarのSHA-256が一致しない場合は、転送の前に失敗する。
成功すると、照合したsidecarのSHA-256を `expected_manifest_sha256` に返す。
手元に照合済みの期待manifestがあるときは、代わりに `--expected-manifest` を使う。

```bash
.agents/skills/tennis-drive/scripts/drive.py download-tree \
  outputs/task/evaluate/example/run-id ./recovered/run-id \
  --expected-manifest ./expected-files.json --progress-file ./download-progress.json
```

`download` との違いは次の3点。

- 期待するファイル集合・SHA-256と、Driveの内容、取得した内容がすべて一致したときだけ成功する。
- 取得後にDriveを読み直し、転送中の変更があれば失敗する。書込み中のフォルダには使わない。
- 既存のコピー先は照合だけを行い、直さない。余分なファイルがあっても失敗する。

期待値を省くと、現在のDriveとの照合だけを行う。来歴の意味は呼出し側が確かめる。

rcloneの起動は、階層やファイルの数によらず、新規取得で5回、既存の再照合で4回。
`--manifest-pins` を使うときは、sidecarを読むために2回増える。

`--progress-file` はコピー先の外に置く。`operation` は `listing` / `downloading` / `verifying` /
`readback` / `completed` / `failed` で、件数とbyte数はその工程での値。同じ工程の間は最大で1秒に1回更新する。

## 同名pathと同一性確認

Driveは、1つのフォルダに同じ名前の項目を複数置ける。pathの途中か対象に同名の項目があると、
どちらかを勝手に選ばず、両方のIDを示して止まる。由来を調べ、正しいほうを人が決める。
残りは、ブラウザのGoogle Driveで改名するか削除する（`drive.py` では、同名の項目から1つを選んで操作できない）。
`list` と `inventory` は、同名の項目もID付きで表示する。

`--expected-id` は、確認済みの対象がまだ同じIDであることを確かめる。
他のクライアントとの排他制御ではないため、同じ対象を並行して整理しない。

## 失敗後の復旧

**`download` / `upload` / `download-tree`**: 同じコマンドをもう一度実行する。残りのファイルだけを転送する。

- 照合が済むまで、`download` のコピー先には何も現れない。取得途中のファイルは、隣の隠しフォルダ
  `.<コピー先の名前>.drive-download` に残り、次の実行が使う。やめるときはこのフォルダを消す。
- `upload` は途中のファイルがDriveに見える。再実行して `verified: true` になれば完了。
- 進捗に `no data in the last minute` と出たら、そのまま待つ。無通信の接続は60秒（`upload` は5分）で切り、続きから転送する。
- 「内容が違う」で止まったときは、どちらが正しいかを確かめてから、別のpathか `--overwrite` を選ぶ。
- 取得中にDrive側が更新されたファイルは、1回だけ自動で取り直す。更新が続くフォルダでは、
  `--include` で書込みが終わったファイルを選ぶ。

**`copy` / `move`**: 既存の場所へは再実行できない。`inspect` で両方の状態を確かめる。
途中まで作られたコピー先を片付けるか、別の名前を使うかを決めてから、やり直す。

**認証エラー**: 設定ファイルの場所と有効性を確かめる（[専用OAuth接続](authentication.md)）。tokenの内容は表示しない。

## テスト

| 対象 | 場所 |
|---|---|
| 分岐と拒否条件（IDと同名を持つメモリ上のDrive） | `tests/unit/skills/test_tennis_drive.py` |
| 実際のrcloneとローカルの保存先 | `tests/integration/skills/test_tennis_drive_cli.py` |
| rcloneプロセスの時間切れ・失敗・進捗 | `tests/e2e/skills/test_tennis_drive.py` |
| この文書とSKILL.mdのコマンド例 | `tests/unit/skills/test_skill_command_examples.py` |
