# Web・TrackNet・Meiji のボールデータ

`data/ball_detection/{web,tracknet,meiji}/` は、それぞれ独立して開ける dataset です。
clip、注釈、撮影時刻、split を事実として記録します。内容の識別子には SHA-256 の dataset digest を使います。
Meiji は `recording_id` と `recording_kind`（`3cam` または `4cam`）で収録を選べます。
設計の経緯は [#4439 の設計書](https://github.com/Motoki0705/tennis-lab/issues/4439#issuecomment-7649540300) を参照してください。

## ディレクトリ構成

| パス | 内容 |
|---|---|
| `clips.jsonl` | camera-clip の安定 ID、収録・camera、保存／native 寸法 `[width,height]`、frame 数、正確な有理数の fps と time base、相対パス、元素材・元注釈の SHA-256。旧 clip ID と並び順を継承 |
| `splits.json` | `train`、`val`、`test` の clip ID 一覧。Web は YouTube 動画、TrackNet は game、Meiji 3cam は収録、4cam は同期 clip が分割単位 |
| `shards/<key>.bin` | camera-clip 内の提示順に連結した JPEG |
| `shards/<key>.npz` | little-endian int64 の `offset` と `length`。配列位置が 0 始まりの frame 番号。先頭 0、正の長さ、隙間なし、終端は shard のファイル長 |
| `hashes.json` | 相対 POSIX パス順の `[path, byte_length, file_sha256]` とその一覧の digest |

| 出自 | 注釈 |
|---|---|
| Web | `annotations/<clip>.jsonl`。clip PTS、確認できた元動画の frame／PTS、注釈対象区間、レビュー、注記、境界、順序付きの球と元座標、遮蔽、補間の support |
| TrackNet | `annotations/<game>/<clip>.csv`。配布 CSV のファイル名、visibility、座標、status と、旧 JPEG store の点種、画像内座標、イベント。公称 fps を使い PTS は 0 始まりの連番。配布 CSV に記載された 0 と空欄は別の値 |
| Meiji | `recordings/<recording>/clips/<clip>/clip.json` に共有 frame 数、各 camera の元動画内の両端を含む frame 範囲、同期 offset と letterbox。各 `camN.jsonl` に点、遮蔽、申告 visibility／confidence、support、注記、元注釈の時刻。4cam の `events.json` は同期 clip 軸の採録イベント、除外、判定不能区間、ポイント判定を保持 |

旧 Web・TrackNet・Meiji 3cam は旧 store の保存画像座標と JPEG byte range を継承します。
Meiji 4cam は CPU で MP4 を復号し、OpenCV の `INTER_AREA` で 1280×720 へ縮小して JPEG Q90 で保存します。
`xy_native` は元の座標です。`xy_image` は x に `(1280-1)/(1920-1)`、y に `(720-1)/(1080-1)`
を掛けた位置です。範囲外の有限座標にも同じ変換を適用します。`reported_visibility` は元注釈の申告値です。
`pts` と `time_base` は MP4 の実時刻、`annotation_pts` と `annotation_time_seconds` は元注釈の値です。
4cam の元注釈が PTS や秒を記録していなければ、その欄は `None` のままです。
遮蔽の申告は `clip.rows` の `reported_occlusion` に残し、明示した遮蔽あり・なしだけを `occluded` の真偽値にします。

## 読込と検証

```python
from pathlib import Path

from src.tasks.ball_detection.data.datasets.reader import BallDataset

dataset = BallDataset(Path("data/ball_detection/web"), "web")
clip = dataset.read_clip(dataset.split_clips("train")[0].clip_id)
sample = clip[0]
bgr = sample.image.read_bgr()  # uint8 (H, W, 3)
print(dataset.digest, sample.pts * sample.time_base, sample.balls)
```

3 出自とも `BallSample` を返します。`clip.rows` は元の出自に対応する型付き行、`clip.info` と `clip.events`
は Meiji の同期情報・イベント文書です。`is_target` は注釈対象区間、`annotated` は旧読込と照合できる処理状態、
`reviewed` は frame のレビュー申告です。空配列は球の記録がない frame、`None` は未記録の値、
空文字は記録された空の注記です。位置未解決の球は `kind="unresolved"` として残ります。
`sample.events` はイベント文書がないときに `None`、文書があり採録イベントがない frame では `()` です。
除外イベントの `cameras_checked` も未記録の `None` と明示した空の `()` を区別します。
`sample.image` は shard のパス・byte offset・長さを持ち、画像は要求時に読みます。

Web への [campaign 公開](../../generate_dataset/frame_store/publishing/README.md) では、レビューの
presence と全境界を保持します。採用済みレビューでは `notes` に各注記の ID・本文・`blocking` の申告を保存します。
`sample.review_notes` から個々の注記を、`sample.notes` から表示用の本文を読めます。
レビュー画面では保留の注記がある点も表示し、採点からは除きます。登録動画は元の recording ID と camera ID を持ち、画像と座標は native、
PTS と support は元動画の軸です。処理を完了した白紙入力は annotated が true、独立したレビュー申告は
未記録のため reviewed が null になります。確認された対象球なし、画面外、最終 unknown を区別します。

dataset digest は `files` 一覧を UTF-8 の空白なし JSON にした byte 列の SHA-256 です。
`hashes.json` 自体は一覧の外に置きます。通常の open は digest、ファイル集合・長さ、clip と split の対応を照合します。
clip を開くときに注釈と index の SHA-256、全 frame の被覆、座標・補間の根拠、Meiji の共有時刻軸を検査します。
画像を読むときは byte range が JPEG 1枚を含むことを検査します。
`dataset.verify_shard(clip_id)` は指定した clip の画像 shard の SHA-256 を初回に照合し、以後はファイルの変更を検出します。
全ファイルの SHA-256 と全 JPEG の境界は、次のコマンドで検証できます。

```bash
.venv/bin/python -m src.tasks.ball_detection.data.datasets /path/to/web --dataset web
```

実験記録の digest と照合する場合は reader の `expected_digest=` または CLI の `--expected-digest` を指定します。

## 旧 store からの変換と照合

一度限りの入口は `.venv/bin/python -m src.tasks.ball_detection.data.datasets.migration` です。
`migrate --help` で出自ごとの原本と出力の引数を確認できます。CLI のパスは絶対パスで指定します。
Web の Drive 回収分は配布コピーの `metadata.json` と対応する `annotations/`、
TrackNet の Drive 回収分は `tennis.tar.zst` の `tennis/tracknet/` を指定します。
書込み時に旧注釈 SHA-256 と照合し、旧 JPEG シャードに同じファイルシステム内でハードリンクを張ります。
`dataset_writer` は同じ親ディレクトリで組み立て、全 camera-clip とハッシュ一覧が揃ってから
ディレクトリを atomic rename で公開します。既存の dataset がある場合はエラーになります。

`compare --receipt <migrateの出力JSON>` で旧 store との全 frame 照合を実行します。
JPEG bytes、同じ OpenCV decoder で復号した画素、寸法、frame／PTS、split、順序付きの点と遮蔽、
イベント、注釈範囲と境界を照合します。Meiji は `--match` で 4cam 原本を指定します。
結果 JSON には元注釈の回収件数、共有 inode、4cam の点種・画素中心範囲外・申告、イベント、
MP4 の復号結果と同期・split の照合結果を残します。変換と実データ照合は CPU の独立 job で実行できます。
