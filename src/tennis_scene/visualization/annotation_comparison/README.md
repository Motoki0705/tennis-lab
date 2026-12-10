# ボール位置とイベント注釈の比較

同じ同期済み映像に、名前を付けた注釈源のボール位置とイベントを重ねます。

```bash
match=data/tennis_multiview/matches/match_001
.venv/bin/python -m src.tennis_scene.visualization.annotation_comparison \
  --media-match "$match" \
  --source "legacy=$match" \
  --source "new=outputs/reconstruction/match_001" \
  --clip clip_000 --clip clip_001 --clip clip_002 \
  --output outputs/annotation-comparison/match_001
```

`--media-match` は `clips/clip_NNN/clip.json` と `clips/clip_NNN/media/camN.mp4` を持つ試合です。
任意の数の `--source NAME=MATCH_DIRECTORY` を指定できます。名前は重複しない印字可能な ASCII にします。
各注釈源は `ai_annotation/{ball_positions,ball_events}/clip_NNN.json` を持ち、映像と同じクリップ ID、
カメラ集合、画像寸法、フレーム数、FPS を使います。イベント注釈の映像 SHA-256 も照合します。
`--clip` と `--camera` は繰り返し指定でき、省略するとそれぞれ全件を対象にします。
比較表だけが必要な場合は `--report-only` を指定します。

作業中のチェックアウトの `outputs/` 配下に新しいディレクトリを指定してください。
そこに `clip_NNN/camN.mp4` と `comparison.json` を書き出します。
映像全体と元の画素から切り出した拡大表示に、注釈源ごとの色と形の輪郭を重ねます。
位置が大きく離れる場合は拡大欄を分割し、各タイルに注釈源の番号を表示します。
下段には注釈源ごとに番号、現在フレームの状態、ボールの4倍拡大と元画像上の座標を表示します。
共通の拡大欄で印が重なる場合や同じ色と形が再登場する場合も、番号付きの各行で位置を確認できます。
時間軸には全イベントの目盛りと現在フレームを示す縦線を描き、各行に最も近いイベントの種類、細分類、フレーム番号を表示します。
種別の異なるイベントが同じフレームにある場合はすべて表示します。フレーム番号は 0 始まりです。
MP4 は元の全フレームと FPS を保ち、H.264、yuv420p、先頭 `moov` で保存します。
1 本が 12 MiB を超える場合は、解像度を保ったまま CRF 23、29、35 の順で試します。
上限に収まる動画だけで出力が揃った時点で、比較表と動画をまとめて確定します。

`comparison.json` には、カメラごとに全組み合わせの位置比較を収録します。
位置ありは元画像の範囲内に座標があるフレームです。
距離は元解像度の画素単位で、10 画素超の割合は双方に位置があるフレームを分母とする 0〜1 の値です。
双方に位置があるフレームが 0 件の場合、距離の統計は `null` です。
イベントは `ball_events` の `events` を使い、クリップごとに全組み合わせを対応付けます。
0.15 秒をフレーム数に丸めた範囲で、時刻だけを使って対応数を最大化し、フレーム差の合計を最小化します。
同時刻の複数イベントをまとめ、片方にしかない時刻と、両側の種類・細分類・フレームを保持します。
終了原因と勝者の `winner_side` は各注釈源の `point_outcome` から読みます。
動画ごとのフレーム数、FPS、符号化情報、容量と、注釈データのハッシュも収録します。
