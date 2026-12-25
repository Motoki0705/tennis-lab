---
name: tennis-drive
description: Find, read, transfer, verify, and organize tennis-lab datasets, checkpoints, and experiment artifacts on Google Drive through one CLI. Use for looking up or reading files on Drive, downloading results, uploading outputs, inventorying, reorganizing, or explicitly trashing project storage, and when preparing Colab inputs or recovering outputs.
---

# Tennis Lab Drive

入口は `scripts/drive.py` だけ。repo rootかworktreeから、下の形でそのまま実行できる。
pathはすべてDriveの `tennis_lab/` からの相対path。認証設定やPythonの指定は要らない。

## よく使う操作

```bash
# 見る・探す・読む（複数をまとめて指定できる）
.agents/skills/tennis-drive/scripts/drive.py list outputs/court_detection ckpt
.agents/skills/tennis-drive/scripts/drive.py search best.ckpt '*.safetensors' --path outputs
.agents/skills/tennis-drive/scripts/drive.py cat outputs/task/run-id/status.json outputs/task/run-id/stdout.log --tail 40

# 取得する・保存する
.agents/skills/tennis-drive/scripts/drive.py download outputs/task/run-id ./recovered/run-id
.agents/skills/tennis-drive/scripts/drive.py download outputs/task/run-id ./recovered/run-id --include metrics.json checkpoints/best '*.yaml'
.agents/skills/tennis-drive/scripts/drive.py upload ./recovered/run-id outputs/task/run-id
.agents/skills/tennis-drive/scripts/drive.py verify ./recovered/run-id outputs/task/run-id
```

- **`list`** は1階層だけ表示する。深く見るときは `--max-depth N` か `--recursive`。
- **`search`** は名前の一部で探す（大文字・小文字は区別しない）。`*` を含めると名前全体、`/` を含めるとpathと照合する。
- **`cat`** は保存せずに中身を読む。1MiBを超えるファイルには `--tail 行数` か `--head 行数` を付ける。
- **`download` / `upload`** のコピー先には、親フォルダではなく新しい正確な名前を書く。
  内容は毎回照合する。中断・失敗したら同じコマンドで続きから再開する。
- **`--include`** は、ファイル名、pathの末尾、globで選ぶ。フォルダを書くと中身を全部選ぶ。何本でも1回で取得する。
- コピー先の内容が違うときは、何も変えずに止まる。`--overwrite` は違うファイルだけを置き換え、余分なファイルは残す。

見る操作は1〜5秒、変更する操作は4〜9秒。転送は、大きなファイルで毎秒8MB前後、小さなファイルで毎秒10〜20個。回線が混むと1MBを下回る。
数百MB以上はバックグラウンドで実行する（1分ごとに進捗をstderrへ出す）。

## 結果の読み方

`list` / `search` / `cat` はテキスト（正確なサイズとIDが必要なら `--json`）。それ以外の結果と、すべての失敗はJSON。

| 終了コード | 意味 | 次にすること |
|---|---|---|
| 0 | 成功。転送では `verified: true` が照合済みの印 | |
| 1 | 操作の失敗 | `error` を読む。pathの間違いなら `names_there` に実在する名前が出る |
| 2 | 引数の誤り | `usage` に正しい形が出る |
| 3 | `verify` の不一致 | `changed` などに違うファイルが出る |

## 守ること

- 削除は、明示的に依頼された対象だけを `trash` でゴミ箱へ移す。ゴミ箱は空にしない。
- 確定した入力データやcheckpointは上書きせず、新しい版のpathへ保存する。
- 実行中のjobは、checkpoint・ログ・設定を途中でもDriveへ保存する。終了時の一括転送だけにしない。
- 認証設定の中身を、会話・ログ・成果物へ出さない。
- Google Docsなどハッシュを持たないファイルは照合できないため、転送の対象にしない。

## 必要なときに読むもの

| したいこと | 読む文書 |
|---|---|
| 置き場所・版・保持を決める、整理や移行をする | [Driveの管理方針](references/storage-policy.md)（配置の正本。他のREADMEへ複製しない） |
| `copy` `move` `mkdir` `trash` `inventory` `quota` `inspect` を使う | [整理と記録](references/commands.md#整理と記録) |
| 固定manifestと照合してフォルダを取得する（`download-tree`） | [閉じたdirectoryの一括取得・照合](references/commands.md#閉じたdirectoryの一括取得照合) |
| 別の認証設定や保存先を使う | [接続設定](references/commands.md#接続設定) |
| 転送が失敗・中断した | [失敗後の復旧](references/commands.md#失敗後の復旧) |
| 認証の初回設定・更新をする | [専用OAuth接続](references/authentication.md) |
| Colabでジョブを動かす | [tennis-colab](../tennis-colab/SKILL.md)（配置の判断はこのスキルに従う） |
