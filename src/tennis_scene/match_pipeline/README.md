# 試合の再構成と統計

`python -m src.tennis_scene.match_pipeline` で元映像と人手入力から試合を構築します。
入口のオプション、人の作業、再開と進捗は [試合を追加する](../README.md#試合を追加する) にあります。

Codex が記録する項目は [AI 注釈の定義](ai_annotation_schema.md) を参照してください。

## 済んだ注釈を取り込む

別のモデルや別の実行で済ませた注釈は、`--annotations` に置き場所を指定して使います。Codex は起動せず、
Codex CLI も要りません。共有コート以降の段は、通常の構築と同じです。

```bash
.venv/bin/python -m src.tennis_scene.match_pipeline \
  data/tennis_multiview/matches/match_002 \
  --output outputs/reconstruction/match_002 --players-per-side 2 \
  --annotations outputs/annotations/match_002
```

置き場所には、選んだ区間ごとに `clip_NNN.json` を1つ置きます。

| 項目 | 内容 |
|---|---|
| `schema_version` | `1` |
| `clip` | クリップ名。ファイル名と同じ |
| `model`・`effort` | 注釈を付けたモデルと effort。Codex の注釈と同じ場所に記録される |
| `media_sha256` | 注釈に使った動画の SHA-256。カメラ ID ごと |
| `annotation` | [AI 注釈の定義](ai_annotation_schema.md)に沿った注釈 |

- 動画は書き出し直さず、試合の `clips/` からコピーします。注釈のフレーム番号と画素は、注釈に使った動画だけで正しいためです。
  動画の SHA-256 が `media_sha256` と違うときや、いまの区間・同期・書き出しの設定と合わないときは停止します。
- 注釈は Codex の出力と同じ規則で検査します。クリップの不足や誤りがあれば、GPU の段に進む前に理由を表示して停止します。
- 取り込んだファイルの SHA-256 は構築の条件に含まれます。注釈を直したら、新しい出力先を指定します。
- 人数がコートの両側で違う練習は、`--players-per-side 1:2` のように2つの数で指定します。前が基準カメラ（既定は最初のカメラ）の
  立つ側 `y<0`、後ろが `y>0` です。試合の中で人数の違うクリップは、`--clip-players clip_000=1` のように1本ずつ指定します。
  成果物の `players_per_side` には、両側が同じなら1つの数、違えば2つの数が入ります。
- 公開済みの試合を作り直す `--rebuild` とは同時に使えません。
  注釈や動画の作り方を選ぶ `--annotation-model` と `--export-encoder` も、既定以外は指定できません。

## A100 の1つのジョブの中で構築する

GPU の段は、既定では共有 training queue に1段ずつ登録します。[meiji-ia](../../../.agents/skills/tennis-meiji-ia/SKILL.md) の
A100 には training queue がないため、`scripts/meiji_ia.py submit` で投入した GPU ジョブの中では `--gpu-stages job` を付けます。

- `submit` には `--gpu-mode shared` を付けます。既定では1つのプロセスしか GPU を使えないため、`--gpu-processes` が2以上なら何も始めずに停止します。
- GPU の段を、このコマンドの子プロセスとして1つずつ動かします。GPU は LSF のジョブが占有しています。
- `meiji_ia.py` の gpu キューのジョブの外で指定すると、何も始めずに停止します。
- 段の期限、プロセス数（`--gpu-processes`）、失敗の記録、完了した段の再利用は、training queue を使う場合と同じです。段の出力はジョブのログに入ります。
- ジョブが途中で終わったら、同じコマンドをもう一度投入します。完了していない GPU の段は、最初からやり直します。
- 出力先は `/hpc_share/$USER` の下に置きます。`/var/tmp` と `/tmp` には置きません（[サーバーの決まり](../../../.agents/skills/tennis-meiji-ia/SKILL.md#守ること)）。
  - `/hpc_share`（NFSv3）は、`renameat2` の `RENAME_NOREPLACE` に対応していません（実測で `EINVAL`）。
  - `match_pipeline` の成果物の入れ替えは普通の改名なので、これでは止まらない見込みです。
  - ただし、`/hpc_share` の上で最後まで構築したことはまだありません。最初は短い試合で試します。
