# 出自ごとのボールデータ

`data/ball_detection/<出自>/` は、それぞれ独立して開ける dataset です。出自は Web・TrackNet・Meiji と、
外部公開データの TTA・TTHQ・Ball-YOLO（卓球・テニス）・LATTE-MV（卓球、擬似ラベル）です。
clip、注釈、撮影時刻、split を事実として記録します。内容の識別子には SHA-256 の dataset digest を使います。
Meiji は `recording_id` と `recording_kind`（`3cam` または `4cam`）で収録を選べます。
設計の経緯は [#4439 の設計書](https://github.com/Motoki0705/tennis-lab/issues/4439#issuecomment-7649540300) を参照してください。

## ディレクトリ構成

| パス | 内容 |
|---|---|
| `clips.jsonl` | camera-clip の安定 ID、収録・camera、保存／native 寸法 `[width,height]`、frame 数、正確な有理数の fps と time base、相対パス、元素材・元注釈の SHA-256 |
| `splits.json` | `train`、`val`、`test` の clip ID 一覧。Web は YouTube 動画、TrackNet は game、Meiji 3cam は収録、4cam は同期 clip、外部4件は動画（LATTE-MV は試合）が分割単位 |
| `shards/<key>.bin` | camera-clip 内の提示順に連結した JPEG |
| `shards/<key>.npz` | little-endian int64 の `offset` と `length`。配列位置が 0 始まりの frame 番号。先頭 0、正の長さ、隙間なし、終端は shard のファイル長 |
| `hashes.json` | 相対 POSIX パス順の `[path, byte_length, file_sha256]` とその一覧の digest |

| 出自 | 注釈 |
|---|---|
| Web | `annotations/<clip>.jsonl`。clip PTS、確認できた元動画の frame／PTS、注釈対象区間、レビュー、注記、境界、順序付きの球と元座標、遮蔽、補間の support |
| TrackNet | `annotations/<game>/<clip>.csv`。配布 CSV のファイル名、visibility、座標、status と、保存画像に対応する点種、画像内座標、イベント。公称 fps を使い PTS は 0 始まりの連番。配布 CSV に記載された 0 と空欄は別の値 |
| 外部4件 | `annotations/<clip>.jsonl`。配布物の値をそのまま保持する（TTA の visibility 符号と座標、TTHQ の球 flag・座標・イベント名、Ball-YOLO の補正後のラベル番号と全 box、LATTE-MV の visibility と座標）。`source.json` に配布元、原本の位置、手動注釈か擬似ラベルか、clip 化の規則、clip にしなかった原本の項目（ファイル・フォルダー、取得しなかったフォルダー）とその理由、どの clip にも入らない frame の行（`outside_clips`） |
| Meiji | `recordings/<recording>/clips/<clip>/clip.json` に共有 frame 数、各 camera の元動画内の両端を含む frame 範囲、同期 offset と letterbox。各 `camN.jsonl` に点、遮蔽、申告 visibility／confidence、support、注記、元注釈の時刻。4cam の `events.json` は同期 clip 軸の採録イベント、除外、判定不能区間、ポイント判定を保持 |

### 保存座標と元画素

元画像を W×H、保存画像を W′×H′ とします。Web・TrackNet・Meiji 3cam の保存位置は
画素単位で、[読込時](rows.py) に `0 ≤ x < W′`、`0 ≤ y < H′` を検査します。
保存位置から元画像上の位置を求めるときは、両軸とも幅比 `W′/W` で割ります。

- Web・Meiji 3cam は元の画素位置 `xy_native` と、両軸に幅比を掛けた `xy_image` を保持します。
  等倍なら比は 1 です。保存位置には最終画素中心と画像端の間の小数も含められます。
- ただし Web のうち登録動画の注釈（`camera_id` を持つ clip）は、[動画注釈の契約](../../annotation/video/README.md) と同じく
  元画素の中心だけを使います。`xy_image` は `xy_native` と同じ値で、`0 ≤ x ≤ W−1`、`0 ≤ y ≤ H−1` を検査します。
- TrackNet は元画像と同寸です。配布 CSV の整数座標は `raw_x`・`raw_y` に残し、
  [変換時](../../generate_dataset/sources/release.py) に x = W は W−1、y = H は H−1 に写して
  `stored_x`・`stored_y` に保存します。例えば高さ 720 の y = 720 は保存画像上で 719 です。

[画像端の位置教師](../README.md#画像端の位置教師) を作るときも、保存した値は書き換えません。

Meiji 4cam は CPU で MP4 を復号し、OpenCV の `INTER_AREA` で 1280×720 へ縮小して JPEG Q90 で保存します。
`xy_native` は元の座標です。`xy_image` は x に `(1280-1)/(1920-1)`、y に `(720-1)/(1080-1)`
を掛けた位置です。範囲外の有限座標にも同じ変換を適用します。`reported_visibility` は元注釈の申告値です。
`pts` と `time_base` は MP4 の実時刻、`annotation_pts` と `annotation_time_seconds` は元注釈の値です。
4cam の元注釈が PTS や秒を記録していなければ、その欄は `None` のままです。
遮蔽の申告は `clip.rows` の `reported_occlusion` に残し、明示した遮蔽あり・なしだけを `occluded` の真偽値にします。

外部4件の clip は、1球の記録がある frame どうしの間隔が `segment_merge_gap` 以下の区間です。前後に `segment_context`
frame を加え、その部分は `is_target=false` です。frame `i` は元動画を提示順に復号した `source_frame_start + i`
番目の frame で、`pts` と `time_base` は元動画の値です。画像は高さが `max_height` を超えるときだけ `INTER_AREA` で縮小し、
JPEG Q90 で保存します。`xy_native` は元画素の番号（画素 `i` の中心が `i`）で、位置は画素中心の格子
`[0, W−1]×[0, H−1]` に限ります（外れた値は読込で停止）。`xy_image` は Meiji 4cam と同じく端点を端点に写した位置
（x に `(W′−1)/(W−1)`、y に `(H′−1)/(H−1)`）で、元の最終画素の中心は保存画像の最終画素の中心になります。
学習の両経路も同じ端点で正規化します（`SelectedClip.endpoints`）。clip には競技（`sport`）と
元動画の相対パスを記録します。配布物の値から球への対応は [external.py](external.py) にまとめています。

区間から `segment_context` より離れた frame の記録（box が複数ある Ball-YOLO のラベル、TTHQ のイベントや球のない行、
LATTE-MV の未検出の行、単一球のない Ball-YOLO の part の全ラベル）は、clip の行と同じ型で `source.json` の
`outside_clips` に動画ごとに残します。`frame_index` は元動画の復号順の番号、`pts` は元動画の時刻、`is_target` は
false です。Ball-YOLO の記録は recording ID、part の offset、動画の補正（`label_shifts`・`dropped_labels`）も
持ちます。補正後のラベルが1つもない Ball-YOLO の part は `excluded` に理由とともに入ります。原本の記録は、clip の行、
`outside_clips`、`excluded` のどれかに必ず入ります。

clip にする frame は、球を1つだけ記録した行です（`external.single_ball`）。間隔が `segment_merge_gap` 以下の
frame を同じ clip にまとめ、前後に `segment_context` frame を足します（`external.stretches`）。生成と読込は同じ関数で
判定し、配布物の解析が課す条件（値域、型、整数の画素、イベント名の並び、box の正の寸法など）は保存した行にも課します。

- open（生成の完了時にも実行）: `source.json` を clip の header と照合します。同じ動画の clip は動画の事実が一致し
  範囲が重なりません。`outside_clips` の行は clip を持つ動画（Ball-YOLO は clip を持つ録画）の、clip の外の frame にあり、
  PTS が増加し、原本の記録を持ち、単一球ではありません。clip と寸法・offset・補正が一致し、補正の範囲は逆転・重複せず、
  part の offset は前の part の frame と重なりません。TTHQ の行は cut の開始 frame 以降です。`excluded` の項目は読まれていません。
- `dataset.check_videos()`（`dataset.verify()` と生成の完了時に実行）: 動画ごとに clip と `outside_clips` の全行をまとめ、frame の重複と PTS の
  逆行がないこと、clip の範囲が上の規則での切り方と一致すること、TTHQ の `none`/`unlabeled` が動画のイベントと合うこと、
  LATTE-MV が frame 0 から全 frame を記録すること、Ball-YOLO の補正範囲がラベルを含むことを確かめます。

読込が確かめるのは、保存した値の型と値域と、上の照合のように教師と座標を一意に決めるために使う条件です。
整数の選択肢（visibility、球の flag、class、向き）は JSON の整数だけを受け付け、`true` や `2.0` を整数に読み替えません。
外部4件の座標と box の小数の欄（TTA・TTHQ の `raw_x`・`raw_y`、Ball-YOLO の box）は、writer が書く `764.0` のような JSON の小数だけを受け付けます。`764` のような整数は受け付けません。
生成器が原本から導く事実は読込では導き直しません。生成時の検査、最終のコードで原本から作り直した結果が live と
byte 単位で一致すること、原本からの逆向き照合で保証します。次のものがこれに当たります。

- LATTE-MV の動画の末尾までの行
- `excluded` の項目と、使っている注釈・動画やその親ディレクトリが重ならないこと
- clip のない Ball-YOLO の part の範囲とラベル
- 同じ録画の part 間で、寸法・競技・注釈の出所が一致すること
- 原本の寸法と `max_height` から決まる保存寸法
- TTA の `release_file` と split の対応
- clip ID の範囲と開始 frame の対応
- TTHQ の cut の開始秒と開始 frame の対応
- 生成中に原本が書き換えられないこと（走査の後にリンクやファイルを差し替えると、作り直しの走査か byte 一致で分かる）

保存した後の書き換えは digest の変化で分かります。digest は学習ごとの選択記録に残り、長系列の窓はその digest で
dataset を開き直します（違えば止まる）。ほかの場面で照合するときは、下の `expected_digest=` を指定します。

| 出自 | 球の記録 | 記録しない値 |
|---|---|---|
| TTA | `V1` 観測、`V2` 観測・遮蔽、`V3` 遮蔽推定、`V0` は位置なしの `unresolved` | |
| TTHQ | flag 2 観測、1 遮蔽推定、0 は球なし。打球・バウンドは `event`、打球・バウンド・ネット・ラリー端・中継の切替は区間の区切り | 球の blur 端点と台の13点は原本の CSV に残す |
| Ball-YOLO | box ごとに中心を観測点にする。YOLO の中心は連続座標（画像が `[0, W]`）なので、画素の番号は `cx·W − 0.5`。複数 box の frame は全 box を `track_id=None` で残す | 遮蔽の申告なし（`occluded=None`） |
| LATTE-MV | visibility 1 を観測点（擬似ラベル）にする。位置は整数の画素番号 | 遮蔽の申告なし。人・ラケット・台・3D 復元は原本に残す |

外部4件には確認済みの空 frame がありません。球の記録がない frame は `annotated=false` です。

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

全出自とも `BallSample` を返します。`clip.rows` は元の出自に対応する型付き行、`clip.info` と `clip.events`
は Meiji の同期情報・イベント文書、外部4件の `dataset.source` は `source.json` です。`is_target` は注釈対象区間、`annotated` は注釈の処理状態、
`reviewed` は frame のレビュー申告です。空配列は球の記録がない frame、`None` は未記録の値、
空文字は記録された空の注記です。位置未解決の球は `kind="unresolved"` として残ります。
`sample.events` はイベント文書がないときに `None`、文書があり採録イベントがない frame では `()` です。
除外イベントの `cameras_checked` も未記録の `None` と明示した空の `()` を区別します。
`sample.image` は shard のパス・byte offset・長さを持ち、画像は要求時に読みます。

Web への [campaign 公開](../../generate_dataset/publishing/README.md) では、レビューの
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
全ファイルの SHA-256 と全 JPEG の境界、外部4件の動画ごとの検査は、次のコマンドで検証できます。

```bash
.venv/bin/python -m src.tasks.ball_detection.data.datasets /path/to/web --dataset web
```

実験記録の digest と照合する場合は reader の `expected_digest=` または CLI の `--expected-digest` を指定します。

## 生成と配布

[生成手順](../../generate_dataset/README.md) で入力を選びます。
`dataset_writer` は同じ親ディレクトリで組み立て、全 camera-clip とハッシュ一覧が揃ってから
原子的に公開します。別の場所へ検証済みの全体または一部をコピーするには
[配布 API](../distribution/README.md) を使います。
