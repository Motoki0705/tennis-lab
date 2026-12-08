# Player Association dataset review

保存済みのcross-cameraデータを読取専用で確認する。全カメラの同期全景とcrop、
camera-local raw ID → 匿名人物ID、ラベル推移、足元、参照boxの被覆を同じframeで辿れる。
全景のbox上には小さいraw IDだけを表示し、人物・cameraの対応はcropと選択パネルで読む。
新規推論・学習・注釈編集・player自動処理の再開は行わない。

## 起動

専用worktreeから実行します。`--dataset-root` は `match.json` と切り出しクリップがある試合ディレクトリです。比較する観測の出力先を `--artifact-root` に指定します。コート向きの `--sides` と保存評価の `--score-report` は任意のartifact root相対パスです。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m src.tasks.player_association.scripts.review_dataset \
  --dataset-root "$PWD/data/tennis_multiview/matches/match_001" \
  --artifact-root "$PWD/outputs" \
  --port 8897
```

閲覧対象の `clips/clip_NNN/annotations/player_association/` に `labels.json` と `review.yaml` を用意します。ラベル内のクリップIDも試合IDを含む形にそろえます。

`http://127.0.0.1:8897`でclip・frame・raw trackを選択する。全景/cropをクリックすると
同じ匿名**選手**がcameraを跨いで強調される。raw timelineの色付き区間と選択パネルの
切替frameからシークできる。URLの`clip/frame/camera/track/report`で表示条件を再現できる。
画像取得は指定frameをCPU decodeするため、大きくシークした際は待ち時間がある。

## 観測とラベルの対応

各reviewの`observe_run`が指定する観測runだけを開き、候補directoryを探索して代替しない。
足元は保存済みのコート校正と向き判定に基づく。raw ID と group ID の関係は
[pipeline README](../../../tennis_scene/pipeline/README.md) を参照する。
開発・未見評価で使った参照データと選定理由は [固定時の記録](../../../../knowledge/nodes/player_association/000006-run-i964-unseen-r16-20261001.md) にある。

## 読み取りと欠測の意味

- `player`: clip内の匿名選手。`non_player`: 除外対象で、camera間同一性の採点・保証はない。
  `null`: 複数人物や背景を含む曖昧boxで採点対象外。未対応raw boxは別状態として表示する。
- raw観測がないframeは空白とする。人物の不在やout-of-frameを推定しない。
  v5のGSI補間boxを実観測やcropへ混ぜない。raw store欠測時はラベルboxのみを示し、raw IDと被覆は不明とする。
- 被覆はIoU≥0.5で照合した**参照box数 / 保存ラベルbox数**。元観測への照合100%でも、
  一度も検出されなかった人物はラベルに存在しないため、全人物のrecallは保証しない。
  曖昧・raw未対応・参照未照合の数と分母は折りたたみで確認できる。
- 足元はbox下端中央のz=0逆投影による推定。足切れ・光線不交差・side/校正欠測を理由付きで無効にする。
  無効点を原点へ描かず、表示範囲外の点も境界へ丸めない。poseや校正はmodel推定でGTとは扱わない。
- 保存scoreは同じ旧run・v3入力・camera/raw ID・segment区間/実観測数・時間格子を照合する。
  異なるrun/世代のrawへ同じ番号だけで結合しない。旧reportにbox内容hashは未保存という限界も表示する。
  保存segment全区間のscoreで、選択frameの再推論ではない。score欠測は0や確率へ変換しない。
- descriptor/配列checksum、schema、source RGB checksum（保存されている場合）、camera・source size・frame格子を確認し、
  不一致時は停止する。`ClipStore`の初期化・writer/runnerを使用せず、storeにlockやcacheを作らない。
  必要なraw/校正配列だけを読み、メモリcacheは最大2clips / 6RGB framesに制限する。

## 構成・検証

`reader.py`がv3/v5の明示readerと欠測状態、`diagnostics.py`が保存score照合、
`service.py`が被覆・timeline・同期frame/crop、`web.py`と`static/`がGETのみの画面を所有する。
CLIはtask-localにあり、共通のPathBoundary/inventory/package-data契約に従う。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m pytest -n 2 \
  tests/unit/tasks/player_association/review \
  tests/unit/tasks/player_association/test_dataset_labels.py \
  tests/unit/utils/configuration
node --check src/tasks/player_association/review/static/app.js
```

テストfixtureは契約検証専用。公開画像はMeiji現物を実ブラウザで表示したものだけを使う。
