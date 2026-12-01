# 未分割の同期映像の再構成

同じ試合を固定カメラで撮影した映像を、ボールの飛行に沿って切り出します。
各窓のボール・選手を復元し、[Auto ingest](../analytics/README.md#build-the-auto-graph) に渡します。
入力は同期オフセット、カメラ映像、同じ収録の共有校正と検出モデルです。
同期オフセットの JSON には `{"cam0": 15.0, "cam1": 0.3337, ...}` のように、
`local_time = global_time + offset_sec` の秒値をカメラID順に指定します。
各映像を `<カメラID>.mp4` として1つのフォルダに置きます。

## 1段目

リポジトリルートから実行し、`$out` に `outputs/auto-windows-v1` のような成果物の版を指定します。
CLI は出力先・完了 JSON・軌道ファイルがワークツリーの `outputs/` 配下にあることを確認します。
例では同期済みの150〜450秒を60秒ずつ書き出します。
連続区間を共通の整数フレーム軸に載せ、1つの境界番号を前のチャンクの終端と次のチャンクの始端に使います。
同じフレームレートのカメラでは、連続区間の元フレームも欠けや重複なく並びます。

```bash
cli=(.venv/bin/python -m src.tennis_scene.unsegmented)
media=(--raw "$raw" --offsets "$offsets" --dataset-id meiji_4cam --video-id video_000)

# CPU
"${cli[@]}" export "${media[@]}" --start 150 --end 450 --chunk-seconds 60 \
  --output "$out/chunks" --report "$out/chunks.json"

# GPU。共有 training queue に登録
"${cli[@]}" ball --dataset "$out/chunks" --video-id video_000 --checkpoint-root ckpt \
  --output "$out/chunk-ball" --report "$out/ball.json"

# CPU
"${cli[@]}" windows --dataset "$out/chunks" --video-id video_000 --store "$out/chunk-ball" \
  --ball-receipt "$out/ball.json" --alignment "$alignment" --alignment-sha256 "$alignment_pin" \
  --config "$window_config" --report "$out/windows.json" --track "$out/ball3d.npz"
"${cli[@]}" export "${media[@]}" --windows "$out/windows.json" \
  --output "$out/window-media" --report "$out/window-media.json"
```

窓の JSON 設定は [WindowConfig](windows.py) のフィールドを受け取ります。
三角測量はピン留めした同じ収録の `aligned_cameras` で行います。
完了済みの検出から2D点の選択だけをやり直す場合は、`ball` に
`--detector-receipt "$out/ball.json"` を追加し、新しい `--report` を指定します。
同じモデル設定と `--output` の store を使い、`--override ball_points.method=wasb`
などで点の選択を指定します。この再実行は CPU で行います。
両段のボール処理はモデルの実行由来の検出を要求します。注釈の import と汎用の `load` 指定はエラーになります。
チャンク境界や3D欠測をまたいで速度を算出することはありません。
窓候補は3D有効フレーム上のボールの飛行で選びます。選手の位置は窓の選択には使いません。
全区間で人物を観測すると人物工程がGPU時間の大半を占め、窓に絞る利点が失われます。
窓の中で得た選手の位置は、残った点間の飛行を含めてC3の状態機械で点を分割する際に使います。
近い飛行をまとめ、`anchor_speed_mps` を指定するとコート付近の強い飛行が窓の支持になります。
窓を支持しない端の弱い飛行を取り除いた後に、前後の余白を時間で取ります。
例えば、強い飛行が10〜11秒、弱い飛行が12〜13秒で後ろの余白が3秒なら、窓に12〜13秒も含まれます。
長い窓は飛行の切れ目で分けます。
窓は重複しない半開区間です。窓の書き出しと再利用は、元動画のSHA-256と同期値、FPSとCRFがチャンクの記録と一致する場合に限ります。
書き出した映像は窓単位で再利用でき、
1つのプロセスが共有の `dataset.json` を登録します。

## 2段目

各工程の完了 JSON と clip store は同じ再構成出力へ保存されます。
映像や入力設定を変える場合は新しい版の出力を指定します。
各工程は窓の `clip.json` と映像の内容、直前の工程の完了記録を照合します。
上流をやり直したときは、その結果から下流の工程を順に実行してください。

```bash
run=(--dataset "$out/window-media" --video-id video_000 --output "$out/reconstruction")

# CPU。共有コートの固定Hを各窓に束縛し、窓の映像でずれを計測
"${cli[@]}" reconstruct court "${run[@]}" \
  --base-court "$court_store" --base-court-sha256 "$court_pin"

# GPU。共有 training queue に登録
"${cli[@]}" reconstruct observe "${run[@]}" --checkpoint-root ckpt

# CPU。ボールで共有コート向きを決め、フレーム別3D候補と選手追跡を作る
"${cli[@]}" reconstruct track "${run[@]}" --players-per-side 2

# GPU。共有 training queue に登録
"${cli[@]}" reconstruct body "${run[@]}" --checkpoint-root ckpt

# CPU。匿名選手IDを連結し、観測リリースを公開
"${cli[@]}" reconstruct release "${run[@]}" --release-name auto-windows-v1
```

`observe` と `body` は `--override` を複数指定すると標準 pipeline のモデル設定を上書きできます。
`track` は [3D姿勢](../multiview_pose/README.md) と [追跡](../multiview_tracking/README.md) を使います。
`body` は [身体復元](../multiview_scene/README.md) の HMR2・GVHMR・身体配置を実行します。
コートのずれや元の検出行の不一致は理由を表示して停止します。
選手枠に欠けがある窓は、残った選手で処理し `missing_player_slots` に不足を残します。
映像内でリンクを初期化するには、先頭5窓に所定人数の外観特徴が揃う窓が1つ必要です。

`$out/reconstruction/releases/auto-windows-v1` を `--release-root`、
その中の `identity` を `--auto-identity-dir` とします。
`release.json` の `manifest_sha256` と `identity_links_sha256` を
対応する ingest 引数に指定します。`--clip-boundaries observed` で
点・サーブ・終了原因・勝者を推定し、同じ入力の版で `metrics generate --mode auto` を実行します。
