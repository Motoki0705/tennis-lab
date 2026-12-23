# 凍結学習窓・共通区間と全フレーム教師

## 全フレーム教師の可変長窓

`all_frames.py`は、clip内のreference-only frameと大きいPTS gapを境界として、
最大T以上の連続区間をすべて採る。プレイ密度・位置教師率では絞らない。
`AllFrameWindowConfig`の実行値を窓の計画に保存する。既定は最大T=pack長128、
pack開始stride16、frame_step=1、gap factor=2.5。Tはpack長を割り切る2以上の偶数とする。

- 学習は区間内のpack長の列をstrideで置き、未登録の末尾開始位置を1回足す。
  trainは有効な位置教師が1枚以上あるpackだけを採用し、T枚ずつに分割する。
  不在だけ・不在と未知だけのpackは学習候補から除外する。validation/testの共通区間・採点集合はこの条件で削らない。
  128枚なら32×4・64×2・128×1で同じframe出現列になる。全maskの子窓も残す。
- 評価は学習packと独立に、共通区間の全frameをstride T/2＋末尾補完の窓で覆う。
  `(abs(2*frame-(2*start+T-1)), start)`が最小の窓がframeを所有する。
  窓ごとの半開`owner_range`へ割当を凍結し、未知frameも含めて一度ずつ所有する。
- [教師方針と評価参照](../README.md#教師と評価参照)を両経路で共有する。

### 窓の準備

```bash
.venv/bin/python -m src.tasks.ball_detection.scripts.prepare_data \
  --data-root /absolute/data --config "$PWD/src/tasks/ball_detection/configs/temporal_data.yaml" \
  --output /absolute/new-windows --window-lengths 32 64 128 \
  --pack-stride 16 --timestamp-gap-factor 2.5
```

[plan.py](plan.py) は `train_T<T>.json` と `evaluation_T<T>.json` に入力の絶対 root、dataset digest、
採用 clip と split の識別子、設定、共通区間・教師・pack・所有範囲の集計とハッシュを保存する。
注釈と画像は読取専用で、画像のコピーやリンクは作らない。出力先は dataset 外の新規ディレクトリを指定する。
準備中は `PREPARATION_INCOMPLETE` が残り、学習と評価は読込を拒否する。
読込時には dataset digest を照合し、要求された split の注釈から教師・窓を再計算して計画と照合する。
`--input-verification lazy` は各画像 shard の初回読込前、`upfront` は読込開始前に対象 shard 全体の SHA-256 を照合する。
照合結果は同じ dataset の worker 間で共有し、その後のファイル変更も検出する。新規実行や再開では改めて照合する。

`prepare_windows(..., teacher_frames=TeacherFrames(...))` は、教師に使うコマを clip ごとの一覧に絞る（`teacher_frames.py`）。
一覧にないコマは画像を入力に残し、教師 code を 0（masked）にする。不在としては教えない。
計画には一覧と出典を `teacher_frames` として保存し、読込時の再計算にも使う。指定しない計画にこの key はない。

各manifestの`summaries[split]`には全共通区間の`common_intervals_sha256`、全frameの`target_identity_sha256`、
frame key末尾に教師codeを加えた`teacher_identity_sha256`、既知教師だけの`scored_frame_sha256`、
pack列の`training_packs_sha256`と件数を保存する。これらはT・学習/評価で一致する。
frame keyはclip_id順・frame順のcompact JSONL `[clip_id, frame_index, 1, exact_native_fps]`。
評価の`owner_identity_sha256`はTごとの所有開始列を別に記録する。

### datasetとpack境界

`FrozenBallWindowDataset` は計画にある T 枚を読む。
画像読込前に区間・教師・pack・owner・hashを検証する。RGBは保存解像度・uint8、時刻は実PTSからの秒とする。

`uv`・`position_valid`・`heatmap_valid`・`frame_indices` と以下の情報を返す。

| field | 意味 |
|---|---|
| `label_kind` | T枚のuint8。0=masked、1=observed、2=reviewed_empty、3=out_of_frame、4=設定で追加した推定正例 |
| `position_weight` / `heatmap_weight` | 各教師の有効 mask を float32 で表した単位重み |
| `pts` / `time_base` / `native_fps` | nativeの整数PTS、秒への分数係数、正確なFPS |
| `pack_index` / `pack_id` / `pack_start` | split内のpack番号、clip/start/pack長によるID、開始frame。評価では`None` |
| `child_index` / `children_per_pack` | pack内の子窓番号と個数。重なるpack間の同一子窓も別出現として保持 |
| `owner_mask` / `score_mask` | 評価窓の所有mask / 所有かつheatmap教師あり。位置採点はさらに`position_valid`で選ぶ。学習では両方false |
| `interval_start` / `interval_stop` | 所属する半開共通区間 |
| `edge_distance` / `edge_bin` | 区間端までの最小frame数 / 0、1–7、8–15、16–31、32–63、64+のcode 0〜5 |
| `edge_distance_seconds` | 実PTSでの最小区間端距離。窓内の左右contextは`frame_indices-start`とTから求める |

`FrozenBallPackDataset(train_manifest, split="train", jpeg_decoder=...)`の1要素は全子窓のlist。
`collate_pack_samples`は完全なpackを並べて通常の窓batchへまとめ、`pack_offsets`で
各抽出出現の子窓境界を返す。同じpackを復元抽出しても出現を結合しない。
組列のRNG・抽出位置、pack全体での拡張、更新全体の損失正規化は学習loopの責務。
拡張を使う場合は分割前の共通packへ同じ変換を適用し、MDDは分割後の各RGB窓から再計算する。
評価には`evaluation_T<T>.json`を窓datasetで読み、`score_mask`を使う。

## プレイ区間レビュー

データセットWebUIのプレイ候補は `intervals.py` がclipのレビュー済み注釈と実PTSから推定する。
短い欠損は前後に球の存在証拠がある場合につなぎ、reference-only frameや大きいPTS gapで区切る。
プレイ候補と位置教師の有無を別々に表示する。操作方法は[WebUI](../../visualization/README.md#プレイ区間の候補)を参照。
