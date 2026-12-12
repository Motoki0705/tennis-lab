# #4439 設計書 — Web・TrackNet・Meiji のボールデータ

現行の 1,800 clip は、画像シャードをそのまま引き継ぎ、出自別の注釈と共通の教師判定コードに移せる。Web の不足分 500 clip は Drive の配布コピーにあり、Meiji 3cam の元注釈 171 件は E 側のアーカイブで全件一致した。

教師の同値性には、**長系列と ConvNeXt で現行の判定をそれぞれ再現する設定**が必要になる。とくに Web の注記付き空フレーム、参考区間、複数球の扱いが異なる。Meiji 4cam は、元の点種に加えて、画素中心範囲外の座標 4,144 件と `out_of_frame` という申告 487 件を保持する。前者には `observed` 3 件が含まれ、後者はすべて `estimated` だった。[親 #4437 の合意](https://github.com/Motoki0705/tennis-lab/issues/4437) · [担当 #4439](https://github.com/Motoki0705/tennis-lab/issues/4439)

## 1. 出自ごとの事実

以下の **旧 store** は、E 側の `data/ball_detection/ball-mix-v2-existing500-720p-20261018` を指す。実体は `ball_detection_frames.v1` で、`index.npz` に教師 mask の列はない。件数は `metadata.json` と `index.npz` を実測した。Meiji 4cam は `data/tennis_multiview/matches/match_001` の `manifest.json`、`clips/*[local path]`、`ai_annotation/ball_positions/*.json`、`evaluation/splits.json` を照合した。

| 出自 | clip・frame 数。順に train / val / test | frame 番号・時刻・画像 | split とカメラの根拠 |
|---|---|---|---|
| **Web** | 1,534 clip・957,242 frame。1,224 / 155 / 155 clip、719,981 / 115,915 / 121,346 frame | clip 内の 0 始まり番号、prepared clip の整数 PTS と有理数 `time_base`。fps は 33 通り、23.976–60。保存は全件 1280×720、元は 1920×1080 が 1,484 件、1280×720 が 50 件 | YouTube 元動画 307 本を 245 / 31 / 31 本に分割。単眼で camera ID・カメラ間同期は未記録。旧 store と [`sources/chat_annotation.py`](https://github.com/Motoki0705/tennis-lab/blob/80d3512d0735607febac6c90b7762dac274b88fa/src/tasks/ball_detection/generate_dataset/frame_store/sources/chat_annotation.py) |
| **TrackNet** | 95 clip・19,835 frame。74 / 9 / 12 clip、16,118 / 1,573 / 2,144 frame | 配布画像の連番。PTS は通し番号、`time_base=1/30` は生成設定由来。元・保存とも 1280×720 | game1–8 / game9 / game10。単眼で camera ID・同期・実測 PTS は未記録。旧 store、配布 CSV、[`sources/tracknet.py`](https://github.com/Motoki0705/tennis-lab/blob/80d3512d0735607febac6c90b7762dac274b88fa/src/tasks/ball_detection/generate_dataset/frame_store/sources/tracknet.py) |
| **Meiji 3cam** | 57 同期 clip、171 camera-clip・88,872 camera-frame。72 / 36 / 63 camera-clip、25,905 / 26,961 / 36,006 camera-frame | 0 始まりの切出し内番号と実整数 PTS。`time_base=1/2997003`、fps `2997003/50000`。元 1920×1080、保存 1280×720 | 収録 `video_002` / `video_000` / `video_001`。57 組すべてで 3 camera の frame 数と相対 PTS 列が一致。元 `clip.json` に同期元、offset、元動画の切出し範囲、letterbox がある。旧 store、元注釈、[`sources/meiji.py`](https://github.com/Motoki0705/tennis-lab/blob/80d3512d0735607febac6c90b7762dac274b88fa/src/tasks/ball_detection/generate_dataset/frame_store/sources/meiji.py) |
| **Meiji 4cam** | 69 同期 clip、276 camera-clip・184,912 camera-frame。既存の scene 評価 split は 47 / 11 / 11 同期 clip、118,412 / 36,380 / 30,120 camera-frame | `frame` は切出し内 0 始まり。注釈の `time_seconds` は公称時刻で、整数 PTS は全行 `null`。元 1920×1080、60000/1001 fps。切出し MP4 276 本の存在を確認し、`clip_000/cam0` で復号用の `time_base=1/60000` を確認 | 1 収録 `match_001`。`clip.json` に同一 clip の 4 camera、元動画の frame 範囲と offset がある。`human_annotation/sync.json` は人手同期。既存評価 split の単位は同一試合内の clip |

| 事実 | Web | TrackNet | Meiji 3cam | Meiji 4cam |
|---|---|---|---|---|
| **点種と遮蔽** | `observed` 647,934、`interpolated` 13,016、`occlusion_estimated` 1,387、`unresolved` 37,358、`out_of_frame` 22,962。遮蔽フラグ付き 2,002 instance。うち 615 は座標未解決。旧 `index.npz` | `observed` 19,024、遮蔽推定 82。配布 `visibility=1/2` は旧 store で同じ `observed`、`3` は遮蔽推定。旧 `index.npz` と `Label.csv` | `observed` 73,684、補間 1,163、遮蔽推定 412、未解決 13,613。全 frame に 1 レコードあり、未解決には座標がない。旧 `index.npz` と SHA-256 一致の元 JSON 171 件 | `observed` 124,268、`estimated` 48,124、`candidate_supported` 6,320、補間 6,200。全行に座標と申告 confidence があり、`occlusion` は全行 `null`。元 `ball_positions/*.json` |
| **不在と未判断** | 0 instance は 234,979 frame。注釈対象区間内で確認済みの空行候補は 185,674。元注釈をローカル照合した 1,034 clip では候補 158,920 のうち 14,343 に注記があり、144,577 は注記なし。画面外は点種で識別できる。空配列だけではプレー球なしの理由は特定できない。旧 index と元 JSON の `reviewed`・`balls`・`notes` | `visibility=0` 相当が 729 frame。不可視の理由は未記録で、画面外・プレー球なし・判断不能を区別できない。旧 index と CSV reader | 空行・画面外・プレー球なしは各 0。未解決 13,613 は別の状態として保存されている。元 JSON の `status` と旧 index | 空行・不在の **state** は各 0。外部 AI が `reported_visibility="out_of_frame"` と申告した 487 行には推定座標がある。画素中心範囲外は推定 4,133、候補支持 4、補間 4、観測 3。元 JSON の `state`・`reported_visibility`・`xy` |
| **複数球・track** | 複数球 394 frame、同時最大 2 球、clip 内最大 5 track ID。旧 `inst_count` と `track_ids` | 最大 1 球。`ball` は reader が付ける clip 内 ID。CSV に ID 列はない | 各 camera-clip に 1 track。元 JSON の `track_id` を保持。別 clip や camera をまたぐ同一球は track ID 自体から確定できない | 各 camera-frame に 1 点。`source`・`target` は `null`。カメラをまたいで対応するのは同期 frame 軸。元 JSON と `clip.json` |
| **イベント・補間根拠** | 型付きイベントは旧 store に未記録。元 JSON の `interpolation_frames`、`interpolation_break`、`notes` を回収する。別工程のイベント注釈は 258 clip が確定済み。 [Web イベント #3136](https://github.com/Motoki0705/tennis-lab/issues/3136) | `status` から hit 516、bounce 523、none 18,067、unlabeled 729。補間 support は未記録。旧 `event` と CSV | 型付きイベントは未記録。元 JSON の補間 1,163 件はすべて前後 2 support、遮蔽推定 412 件は 4–13 support。`segment_id`、`break_before`、推定根拠も元 JSON にある | 点注釈の `support_frames`・`break_before` は全行 `null`。別の `ball_events/*.json` 69 件に採録イベント 620、除外イベント 293、判定不能 33 件 |
| **注釈者とレビュー** | chat annotation。旧 index で全 frame が `annotated=true`。元 JSON は `reviewed`・clip の `status/issues` を保持し、独立レビュー者は未記録。学習対象外の参考区間は 126,890 frame | 配布注釈。旧 reader は全行を処理済みとして登録。注釈者・独立レビューは CSV に未記録 | 元 `review` は AI/CV 補助のレビューを記録。123 camera-clip の旧 v3 公開集合では、観測 53,141、補間 840、遮蔽推定 353、最終 unknown 9,206。残り 48 件も元の点を保存し、プレー球の条件は個別の根拠に従う。[v3 移行記録](https://github.com/Motoki0705/tennis-lab/tree/80d3512d0735607febac6c90b7762dac274b88fa/knowledge/runs/run-ball-v3-migration-20261113) | 点の `created_by` は全 69 件 `unknown_external_ai`。人手の同期・区間・採点と、別工程のイベントレビューをそれぞれ記録する。点の独立レビューは未確認 |

## 2. 元注釈の所在と変換元

ローカルでは worktree の `data`・`outputs`、メイン repo、E 側の実体、E 側 `archive/` を確認した。Drive は `gdrive:tennis_lab` を対象に、tennis-drive の `list --path … --max-depth …` と `inspect … --metadata-only`、配布コピーの `rclone lsjson --files-only --hash`、選択したファイルの SHA-256 照合を使った。接続先を限定しない Drive 名称検索も `Label.csv`、`expansion_20261012`、両 archive 名で行い、ヒットはなかった。`outputs` 全体を深さ 5 まで走査した検索はタイムアウトしたため、所在の結論は下表の照合済みパスに基づく。

| 対象 | ローカル | Drive と変換時の判断 |
|---|---|---|
| **Web 500** | `outputs/chat_annotation/expansion_20261012/annotated/` は元パスと E 側で見つからなかった。ほかの 1,034 件は E 側の `outputs/chat_annotation/annotated/processed/ball/` にあり、**全件**の SHA-256 が一致した | `outputs/chat_annotation` は Drive の同名パスにない。`data/ball_detection/ball-mix1800-720p-all-frame-train-val-v1/annotations/` には 500 件すべてがある。配布 `metadata.json` で clip ID を引き、`distribution.json` の SHA-256 が旧 store の 500 件すべてと一致。実ファイルは冒頭 3 件で SHA-256 を確認。変換時に 500 件全体の実ファイルを照合する。配布 test 側は同名 `shards` が 3 件、注釈の列挙は空。test の元 JSON はローカルの 1,034 件側を使える。[配布記録](https://github.com/Motoki0705/tennis-lab/tree/80d3512d0735607febac6c90b7762dac274b88fa/knowledge/runs/run-ball-portable-distribution-20261023) |
| **TrackNet** | `data/tennis/tracknet/game*[local path]` は元の位置にない。E 側 `archive/external_datasets/racket_sports/raw/tracknet/extracted/Dataset/` の `game1/Clip1`、`game4/Clip5`、`game8/Clip8`、`game10/Clip1` は全 4 CSV の SHA-256 が一致。`Dataset.zip.members.tsv` には 95 CSV の項目がある | Drive の `data/tennis` は見つからなかったが、`data/tennis.tar.zst`（15.81 GB）の先頭範囲を `rclone cat --count … \| zstd -dc \| tar -tf -` で読み、`tennis/tracknet/game8/Clip8/Label.csv` の収録を確認した。Drive 内 95 件の全展開・SHA-256 照合は変換時に行う。回収できない行は旧 index から使い、区別が失われた `visibility=1/2` の原値は `null` とする |
| **Meiji 3cam** | 旧綴り `data/tennis_multivew/processed/meiji_3cam` から、E 側 `archive/tennis-recordings/processed/meiji_3cam/dataset/videos/` に移動していた。**171/171 件の SHA-256 と全 frame の PTS が旧 store と一致**。別の `outputs/chat_annotation/migration/archive/ball-v2-v3/<sha>[local path]` でも 123 件が一致 | Drive の旧綴り直下には見つからず、`data/tennis_multiview/processed` には 4cam 素材がある。Drive の `data/meiji_3cam.tar` は過去の内容監査で `video_000`・`video_001` の 99 件が一致。変換には全 171 件が揃うローカル元 JSON と `clip.json` を使う。[archive の照合記録](https://github.com/Motoki0705/tennis-lab/blob/80d3512d0735607febac6c90b7762dac274b88fa/knowledge/runs/run-ball-v3-migration-20261113/archive-inspection.json) |

Web の注記は長系列の負例を再現するための必須入力。配布コピーの SHA-256 が合わない場合、注記の有無を旧 index から補完せず、影響 clip と候補空 frame 数を示して同値検査を保留する。

## 3. 保存形式と読込

| 合意 | 設計 |
|---|---|
| **出自ごとに独立** | `data/ball_detection/{web,tracknet,meiji}[local path]`。各 root に `clips.jsonl` と `splits.json` を置く。clip の安定 ID、元の収録[local path] ID、camera、寸法、fps・time base、画像と注釈への相対参照、元素材と元注釈の SHA-256 を記録する。Meiji 内では収録 ID と `3cam` / `4cam` で区別する |
| **共通画像シャード** | camera-clip ごとに `shards/<key>.bin`。presentation 順に完全な JPEG byte 列を連結する。`shards/<key>.npz` は little-endian `int64` の `offset`・`length` の 2 列を持ち、配列位置が clip 内 frame 番号になる。先頭 offset 0、正の length、byte range の隙間・重複なし、末尾は実ファイル長と一致する。旧 `.bin` と byte range を流用できる。[旧 builder](https://github.com/Motoki0705/tennis-lab/blob/80d3512d0735607febac6c90b7762dac274b88fa/src/tasks/ball_detection/generate_dataset/frame_store/builder.py) |
| **Web 注釈** | `annotations/<clip>.jsonl` に frame 番号・clip PTS・元 frame 番号と PTS が確認できる場合はその値、準備時の注釈対象／参考区間、`reviewed`、`notes`、境界、順序付きの球一覧。各球に track ID、点種、座標、遮蔽申告、補間 support を保持。空配列、未判断、画面外を表現できる |
| **TrackNet 注釈** | `annotations/<game>[local path]<clip>.csv`。1 行 1 frame で `frame_index,pts,filename,visibility,raw_x,raw_y,raw_status,kind,stored_x,stored_y,event`。空欄は欠損。`visibility=0` と CSV に実在する数値 `0` を保存し、読み込んだ位置は `null`。CSV 原本が欠ける場合も、旧 index で確認できる点種・画像内座標・イベントは保持する。公称 fps 由来の時刻を clip メタデータで明示する |
| **Meiji 注釈** | `recordings/<recording>[local path]<clip>[local path]` に共有 frame 軸、camera の元範囲・同期 offset・letterbox・撮影情報。`camN.jsonl` に camera ごとの PTS、元の状態、点種・座標・遮蔽・可視性の申告・support・注記・レビュー出自。4cam の `reported_visibility` と confidence は申告値として保存し、既存イベントは `events.json` に clip 軸で記録する。旧 3cam の stored 座標と元座標、4cam の範囲外座標を保持できる |
| **共通サンプル型** | 3 reader が、`dataset / clip_id / recording_id / camera_id / frame_index / split`、画像への参照と stored/native 寸法、整数 PTS・有理数 `time_base`・元時刻、注釈範囲、処理／レビュー状態、順序付きの球、記録された不在理由・イベント・境界を返す。球は `track_id`、点種、`xy_image`、分かる場合の `xy_native`、遮蔽、元の可視性／位置の申告、support を持つ。`null` は未記録。明示した空配列、空文字の注記、位置未解決と区別する |
| **教師はコード** | 共通サンプルと実行設定を入力に、使用する点、位置教師の有効性、heatmap の正例／負例／対象外、位置・heatmap の重み、評価用の参照を返す。点種の選択や、プレー球として記録された track に絞る方針はここで適用する。DataModule は窓を作り、既存の画像変換・augmentation・教師テンソル生成を使う |
| **版と旧契約の廃止** | dataset の名前・メタデータ・注釈は版名、`schema_version`、`target_semantics`、保存済み教師 mask・重みを持たない。source reader は現行契約を厳格に検証する。旧形式の解釈は一度限りの変換に閉じ、通常の reader と設定は同じ切替で更新する |
| **内容ハッシュと実験記録** | 画像シャード、画像 index、正規の注釈・メタデータ・split を、root 相対 POSIX path 順に `[path, byte_length, file_sha256]` にする。この UTF-8 の正規化 JSON の SHA-256 を dataset digest とする。絶対パス・mtime・inode・集約ハッシュ自体は算出対象外。実験記録には選択した dataset ごとの digest、採用した clip／split の一覧またはその digest、解決済みの教師・窓・混合設定、seed、Git commit を残す。再開時も照合する |

選択はコード設定に置く。`data.datasets` で reader と相対 root を選び、Meiji の収録選択も明示できるようにする。`data.teacher` は既定を `observed_only` とし、学習入口が下表の窓・監督契約を選ぶ。混合比は train のみへ適用し、ConvNeXt は窓、長系列は 128-frame pack を抽選単位にする。現行比較では ConvNeXt の 8,000 窓・等比・seed 1234 と、長系列の全候補 pack からの一様復元抽選を再現する。等比分配の端数順、候補順、固定 seed の抽選列も合わせる。val/test は指定 split の自然な集合を使う。[ConvNeXt データ設定](https://github.com/Motoki0705/tennis-lab/blob/80d3512d0735607febac6c90b7762dac274b88fa/src/tasks/ball_detection/configs/data/rgb_sequence.yaml) · [ConvNeXt sampler](https://github.com/Motoki0705/tennis-lab/blob/80d3512d0735607febac6c90b7762dac274b88fa/src/tasks/ball_detection/data/components/source_mix_sampler.py) · [長系列 sampler](https://github.com/Motoki0705/tennis-lab/blob/80d3512d0735607febac6c90b7762dac274b88fa/src/tasks/ball_detection/training/temporal/packs.py)

## 4. 既定教師と現行経路の対応

| 条件 | 長系列 DPT・query | ConvNeXt heatmap |
|---|---|---|
| 観測点 | 注釈対象内で確認済み、かつ単一 `observed`。位置と heatmap の正例 | 確認済みで除外点種を含まなければ、全 `observed` の peak を採用。複数 peak の合成と評価用の単一観測参照を別々に再現 |
| 画面外 | 確認済み・注釈対象内・単一 `out_of_frame` が全 0 heatmap 負例 | `out_of_frame` 自身に peak はない。観測点と同居する場合、残る観測点と frame 全体の点種で判定 |
| Web の空行 | 確認済み・注釈対象内・0 球に加え、元 JSON の `notes.strip()` が空。元ファイルのハッシュと frame 対応を移行時に照合 | 確認済みの空行は負例。注記ありと参考区間内の空行も現行の判定に含まれる |
| TrackNet の空行 | `visibility=0` 由来の確認済み 0 球を、現行の `reviewed_empty_evidence` と同様に負例に採用 | 同じ 729 frame を負例候補に採用。実際に使う frame は各窓の集合に従う |
| 未解決・推定・未レビュー | 除外。複数球も長系列の単一点教師から除外 | 補間・遮蔽推定・未解決を 1 件でも含む frame と未レビュー frame を除外 |
| 窓と所有範囲 | 参考区間と PTS gap が境界。最大 T=128 が載る区間、pack 128・stride 16・末尾補完。train は観測正例を含む pack を T=32/64/128 に分割し、全 mask の子窓も保持。評価は T/2 stride と末尾補完で、最も中心が近い窓が所有。同距離は早い開始位置 | 既定 T=8。train stride 1 で教師あり窓を採る。val は教師なし窓も保持し末尾を補完。test は現行の `validation=False` 分岐を再現。参考区間を含め、画像と座標の変換・評価時の `source_scale` を引き継ぐ |

根拠は [`supervision.py`](https://github.com/Motoki0705/tennis-lab/blob/80d3512d0735607febac6c90b7762dac274b88fa/src/tasks/ball_detection/data/supervision.py)、[`store_dataset.py`](https://github.com/Motoki0705/tennis-lab/blob/80d3512d0735607febac6c90b7762dac274b88fa/src/tasks/ball_detection/data/store_dataset.py)、[`all_frames.py`](https://github.com/Motoki0705/tennis-lab/blob/80d3512d0735607febac6c90b7762dac274b88fa/src/tasks/ball_detection/data/windows/all_frames.py)、[`hybrid.py` の不在根拠と区間判定](https://github.com/Motoki0705/tennis-lab/blob/80d3512d0735607febac6c90b7762dac274b88fa/src/tasks/ball_detection/data/windows/hybrid.py)。長系列が使う不在根拠・区間判定は、#4440 で hybrid 経路を削除するときも残存経路側へ移す。

旧 reader で 1,800 clip を照合すると、ConvNeXt の窓選択前の正例／負例／対象外は、Web **647,540 / 257,941 / 51,761**、TrackNet **19,024 / 729 / 82**、Meiji 3cam **73,684 / 0 / 15,188**。長系列は共通区間に **1,762 clip・936,091 frame**、訓練候補に **30,478 pack**。Web の長系列では単一観測 **578,466**、単一画面外 **19,825** を確認した。配布から回収する 500 件については、注記を反映した空行負例数を全ファイル照合時に確定する。

現行の ConvNeXt 設定既定は `ball-mix-v2` の **1,300 clip**。この集合は 1,800 clip 側と照合し、対応する 1,300 シャードの inode、split、フレーム列、点種・座標列に差分がなかった。したがって、同値検査は **実際の既定 1,300 clip** と、旧設定の data root を差し替えた **親指定 1,800 clip** の両方で成立させる。4cam の採用は、どちらの同値検査とも別の設定にする。

## 5. 変換・同値検査・削除の順序

| 段階 | 手順と受入証拠 |
|---|---|
| **旧 1,800 clip の変換** | 旧 `metadata.json`・`index.npz`・シャードの SHA-256 と clip 対応を固定。画像は E 内で新パスへハードリンクし、別 filesystem では同一 bytes をコピーして照合する。既存 byte range と stored float32 座標を引き継ぎ、元注釈で裏付けられた native 座標・注記・support・撮影情報を追記する。元注釈との食い違いは clip・frame ごとに報告する。シャード本体は旧 1,800 本で **185.46 GB**。旧 store 間では 1,300 本および 1,330 本の共有を実測している |
| **4cam の取込み** | `manifest.json` から 69 clip と 4 camera を解決し、`clips/*[local path]` の SHA-256・寸法・復号 frame 数・実 PTS を照合する。clip 内の同じ番号で注釈を join し、元カメラの範囲、offset、公称秒と復号 PTS を保持する。決定した解像度で Q90 JPEG を一度生成する。720p 案では `INTER_AREA` を使用し、保存座標は明示した端点対応で変換する。native の範囲外座標と点種もそのまま保存し、教師には範囲を検証して渡す。184,912 行、4 種の件数、範囲外 4,144 件、申告の画面外 487 件、イベントと同期を照合する |
| **全 frame の照合** | 旧・新を `clip_id / camera / frame_index` で join。同一 decoder で JPEG byte range と復号画素、寸法、frame 番号、PTS・time base・fps、収録・split、順序付き track／点種／遮蔽／座標／イベント、対象範囲と境界を比較。旧 float32 の有限値は完全一致、欠損の位置も一致。許容差分は保存ファイル・内部行番号、`NaN` と `null` の表現、元資料から追加した事実。追加した事実による既定教師の差は個別承認事項とする |
| **学習入口の照合** | 長系列は T=32/64/128 別に区間・pack・子窓・owner range・点と mask・重み・固定 seed の pack 列を比較する。ConvNeXt は train/val/test の窓・固定 seed の混合列・変換後 RGB・座標・visibility・`supervised`・heatmap・評価参照を比較する。まず augmentation 無効・同じ decoder で全 frame の判定差分 0 を確認し、その後、固定 seed の代表変換と両経路の短い学習を実行する |
| **切替後の扱い** | シャードと注釈の検証、両学習入口の短い実行、下表の利用箇所の切替、新配置の再読込が揃ってから旧ローカル store・派生物・Drive 配布版の削除へ進む。回収した元注釈と照合記録を先に確保する。ハードリンク分の解放容量は、削除するパスの見かけの容量と分けて実測する |

## 6. 利用箇所と切替

検索は作業 HEAD の `src`、`scripts`、`tests` を対象に行い、直接の import に加え、設定・引数・間接の snapshot 参照を追った。

```bash
rg -l 'BallFrameStore|BallStoreDataset|BallStoreDataModule|ball-mix-(v[12]|1800)|ball_detection_frames\.v[1-4]|video_ball_annotation\.v[23]|ball_detection\.annotation\.video|target_semantics|ball_detection_player_poses|tennis_dataset:ball_detection|ball_detection\.data\.(store|windows)|ball_detection\.generate_dataset\.frame_store' src scripts tests
rg -l 'ball_snapshot|--ball-store|--train-manifest|BallAnnotationImporter|SourceMixSampler|training\.temporal|training\.convnext_heatmap' src scripts tests
```

| 利用箇所 | 切替 |
|---|---|
| **`src/tasks/ball_detection` の data・training・evaluation** | `data/{store,store_dataset,store_datamodule,supervision,annotation_states}.py`、`data/windows/{all_frames,all_frame_manifest,all_frame_preparation,dataset}.py`、`training/{convnext_heatmap,temporal}[local path]`、`evaluation/{heatmap_cli,temporal_cli,runner,dataset_provenance,holdout_inference,holdout_metrics}.py` を、共通 reader／教師[local path] digest に接続。`configuration.py` と `configs/{data/rgb_sequence,train,eval,visualize,preview_augmentation,preview_heatmaps,generate_dataset,train_meiji_mixed}.yaml` の単一 store 選択を更新する |
| **ball_detection の生成・注釈・表示** | `generate_dataset/frame_store/{sources,publishing}[local path]` と `data/distribution/` の旧出力を出自別の writer と配布の単位へ切替。`annotation/video/{contracts,inputs,io,usage,agent}[local path]` は版のない観測事実の API に更新。`dataset_statistics/`、`visualization/{review,io,preview,presentation}[local path]`、`scripts/{generate_dataset,prepare_data,review,preview,visualize*}.py`、可視化・統計 YAML を新 reader へ接続。#4440 の削除対象の学習・評価・config は同子に従う |
| **`src/tennis_scene`** | `ball_positions.py`、`evaluation/annotation_acceptance.py`、`pipeline/imports/video_ball_annotations.py`、`pipeline/components/ball/ball_annotations.py` と、呼出元 `pipeline/{direct_annotation,orchestration}[local path]`、`match_pipeline/{ai_annotation,geometry,reconstruction}.py`、`visualization/annotation_comparison/` を追従。native 座標・実 PTS・media SHA・camera 順を照合し、処理済み・座標利用可・観測／推定を共通の事実から導く。`configuration/pipeline.py` と `configs/pipeline.yaml` の direct annotation を回帰確認する |
| **`src/tasks/event_vlm/web_events`** | `__main__.py`、`inventory.py`、`campaign.py`、`evidence.py`。`--ball-store` の参照先を Web reader に切替。既存 1,034 clip の同一 JPEG・全 PTS・注釈対象／参考区間・元 annotation SHA を照合する。prepared MP4 への参照と JPEG での閲覧は新 reader で両方検証し、既存 inventory の入力識別を再固定する |
| **`src/tasks/player_detection/annotation/pose` と `person_tracking/review`** | `pose/{dataset,selection,selected_pose,expansion,corrected,publisher,publication}.py` と `person_tracking/review/sources.py`・README。`BallFrameStore`、`shard_name(index)`、旧 `ball_snapshot` への結合を、clip ID・画像内容・frame/PTS・寸法で解決する。採用 pose と raw 観測を表示する回帰確認を行う |
| **`src/tasks/annotation`** | `configuration.py`、`contracts.py`、`local_videos.py`、`reviews.py`、`video_services.py`、`services.py`、`local_controller.py`、`production.py`、`operations.py`、`scene_workflow.py`、`recovery.py`、`review_progress.py`、`benchmark/blank.py`、`storage_comparison.py`。登録・白紙入力・編集・完了判定・再開・公開を新しい観測契約と writer に接続する。Web の元形式を読む `migration/legacy_format/` は一度限りの変換側で使う。継続学習の接続は #4440 |
| **`src/utils/configuration` とドキュメント** | `inventory.py` の Hydra 構成、公開 CLI、境界 validator、dispatch を新しい設定と入口へ更新。関連 README の起動例、`src/tasks/base/visualization/detection/README.md` の store 選択、knowledge の再現記録を追従。長系列の DPT・query 変種の削除判断は、使用実績も集める [#4440](https://github.com/Motoki0705/tennis-lab/issues/4440) の一覧を使う |
| **テスト・ベンチマーク** | `tests/unit/tasks/ball_detection/{data,generate_dataset,annotation/video,training,visualization}[local path]`、`test_configuration_semantics.py`、`tests/integration/tasks/ball_detection/test_{store_pipeline,all_frame_windows,temporal_heatmap_training,sequential_temporal_training,validation_candidates,video_publication,migration_publication}.py`、同 `convnext_contracts.py`、`tests/support/tasks/ball_detection/`、`tests/benchmarks/ball_detection/`。外部境界は `test_web_campaign.py`・`test_inventory.py`、`test_review.py`、`tests/unit/tasks/player_detection/annotation/pose/`、`tests/integration/tasks/player_detection/test_annotation_publication.py`、`tests/{unit,integration}[local path]`・`tests/e2e/tasks/annotation/test_workflow.py`、`test_ball_annotation_imports.py`・`test_ball_positions.py`・`test_annotation_acceptance.py`、`test_discovery.py`。各 fixture を新契約にし、上の一致条件と、誤った frame・ハッシュ・座標の拒否を既存の検証入口で確認する |

## 7. 親の判断事項

| 論点 | 選択肢・推奨・影響 |
|---|---|
| **4cam の解像度** | **720p を推奨。** train/val/test から各 2 clip、4 camera、各 3 時点の計 72 frame を Q90 で測定した。平均は 720p が 142,349 B/frame、1080p が 275,428 B/frame。184,912 frame に外挿して **26.3 GB 対 50.9 GB**。720p は既存画像と同寸で保存量が約 24.6 GB 少ない。1080p は微小球の画素と原寸レビューを優先できる。切出し MP4 約 3.08 GB を元素材として参照できる。JPEG 容量は標本からの見積もり |
| **不在ラベルのない出自** | **同値設定では TrackNet の 729 を現行どおり扱い、Meiji では確認できる点だけを教師に採ることを推奨。** TrackNet の「理由が明確な不在だけ」という設定では 637 / 30 / 62 frame が train/val/test の負例候補から外れ、窓選択と評価分母が変わる。Meiji 3cam の未解決 13,613 を不在へ昇格させる根拠はない。4cam で 487 件の AI 申告を負例に使う案は、既存同値設定から独立した方針として判断できる。4cam はまず `match_001` 単位で保留し、scene 評価と学習で同じ収録を共有するか決めてから混ぜることを推奨 |
| **旧版に紐づく player pose** | **承認済み結果とレビュー参照を画像に結び直す案を推奨。** person_tracking の README の既定例は v1 を使用し、ball review の補助表示にも経路がある。v1 は承認 442、v2 は 493、partial-resume は 8。重複を除くと **501 clip**。全承認分で対応先と JPEG inode、寸法、frame 番号、PTS、対象区間が一致し、各 review ファイルの存在を確認した。移植時に payload digest と raw／review の依存を確認する。全再生成は推論と採否確認を伴い、削除を選ぶ場合は両レビュー入口の該当機能も整理する。長系列の現行入力は `mdd_only`、ConvNeXt のデータ入口にも pose 入力はない |

調査 HEAD は `80d3512d0735607febac6c90b7762dac274b88fa`。旧 reader による教師集計、元注釈・配布 manifest の照合、4cam の棚卸しと容量計測まで実施した。TrackNet の Drive 内全 CSV と Web 500 件の全実ファイルのハッシュ照合、新 reader での同値検査、短い学習は後続の受入作業。コード・データの変更は 0 件。validator は指定なし、試行・完了とも 0 回。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":null,"head":"80d3512d0735607febac6c90b7762dac274b88fa","verification":[{"status":"passed","summary":"旧1,800 clipの教師・splitとMeiji 4camの184,912行を実測し、ConvNeXt既定の1,300 clipが画像・注釈・splitで一致することを確認"},{"status":"passed","summary":"Webの欠落500件をDrive配布manifestで照合し、実ファイル3件のSHA-256が一致。Meiji 3cam元注釈171件とTrackNetローカルCSV4件のSHA-256が一致"},{"status":"not_run","summary":"TrackNetのDrive内全CSVとWeb配布500件の全実ファイル照合、新readerの同値検査と短い学習は後続の受入作業"}]}