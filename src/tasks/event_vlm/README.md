# 詳細イベント分類の入力契約

明治4視点の multiview-v4 から、候補ごとに 1920×1080・60000/1001 fps の最大窓を作る。採用済み620件を `oracle_gt`、coverage-r2 の固定ピークを `upstream_pred` として同じ契約で保存する。教師生成・学習・評価は `derive_input` で選んだ元フレームと視点を使う。

| 成果物 | 内容 |
| --- | --- |
| `candidates.jsonl` | 候補ID、clip、split、由来、元フレーム、各視点の元PTSとtime base。既知の注釈ID・ラベルと、該当する上流ピーク・照合結果を含む |
| `windows.jsonl` | 候補IDで結合する最大窓。元フレーム範囲、元と窓のPTSクロック、各映像の相対パス・SHA-256 |
| `labels/` | 採用注釈と除外注釈の根拠・来歴、判定不能区間 |
| `upstream/` | 69本の元フレームごとの確率と、事前学習・融合重み、保存済みtest予測のpin |
| `matches.json` | split別の照合内訳、予測ごとの対応、独立したFN一覧 |
| `manifest.json` と `SHA256SUMS` | 入力・コード・エンコーダ設定・出力一覧の固定と、全保存ファイルの照合 |

## 最大窓の前後長

最大窓は候補の前 **2秒**、後 **3秒**。秒を元FPSでフレームへ換算して切り下げ、候補を含む半開区間にする。先頭・末尾はclip境界で切り、各候補の元フレームを保存する。

固定V4の隔たりを `context` コマンドで計測した。下表は元フレーム単位。分位点は並び替え後の添字を切り下げた値で、中央値は2点の平均を許す。

| 観測区間 | n | 中央値 | p90 | 最大 |
| --- | ---: | ---: | ---: | ---: |
| 採用された隣接イベント間 | 551 | 41 | 91 | 829 |
| サーブ注釈の確認区間の前方 | 94 | 18 | 18 | 383 |
| サーブから次のネット接触またはバウンド | 94 | 43 | 82 | 91 |
| ネット接触の直前の打球から接触 | 31 | 24 | 43 | 56 |
| ネット接触から次に注釈されたバウンド候補 | 31 | 23 | 30 | 80 |
| ネット注釈の確認区間の後方 | 31 | 80 | 500 | 927 |
| サービスレットから次のサーブ | 4 | 494 | 500 | 909 |

次のバウンド候補には元注釈の除外記録も含めた。各事例の由来は `context.json` に残る。cam2・cam3 の実映像を12フレーム間隔で確認した範囲では、clip_000 f132 の上手サーブは f60付近から立ち位置を変え f96付近でトスに入り、clip_023 f395 は f323–347付近で構えに入った。clip_039 f613 の下手サーブでは f541付近から前傾し f565付近でラケットを後方に伸ばした。前2秒は約1.2秒前の動作と打球前の姿勢を含む。後3秒は着地までの間隔を含み、短い入力で映る返球・構えの解除も比較できる。クリップ境界による欠けや、サービスレット4件の打ち直しなど5秒窓を越える根拠が必要な場合は `unresolved` を使える。

各視点の固定入力バイトと元フレーム／PTSを確認する。H.264の固定設定で窓の開始フレームを独立デコード可能にして、同じclip・視点を一度だけエンコードする。出力MP4はフレームを間引かず、各窓のPTSを0にそろえる。同じclipで範囲が完全に一致する候補は映像ファイルを共有する。窓フレーム `k` の元フレームは `source_start + k`。対応するPTSはそれぞれの `first_pts + frame * pts_step` で求め、時刻へ変換するときは対応する time base を使う。

## 候補照合とsplit

coverage-r2 Shared seed 42 は [#2712](https://github.com/Motoki0705/tennis-lab/issues/2712) の L 対照を使う。公開済みtest 11本のピークを再現し、train・valを含む69本を同じ重みと全長特徴で推論する。V4の47/11/11 splitに揃え、clip内の近接窓と各視点を同じsplitへ置く。元収録のclip時間範囲とカメラごとの物理フレーム範囲も照合する。

確率0.5以上、同クラスのピーク間隔3フレーム。clip・kind別に±2フレーム以内で一致数最大、時刻差最小の対応を採る。certain/probable の既知接触は判定不能区間でも一次照合に使う。未照合ピークは coverage 外、uncertain近傍（当該kind）、unknown近傍（全kind）、V4除外注釈の前後2フレーム（全kind）を `unscored` とする。除外注釈の証拠とIDは保持し、ポイント外の接触も学習用の非接触ラベルから区別できる。

残りは同kind・±2フレームの照合済みGTへ重なる `duplicate`、未照合GTへの別kind・±2フレームの `misclassified`、同kind・3〜5フレームの `timing_shift` の順に調べ、残りを `fp` とする。誤分類と時刻ずれの参照も1対1で、一次照合に失敗した既知接触はFN一覧に残る。split別の偽陽性割合は `(misclassified + duplicate + timing_shift + fp) / (tp + misclassified + duplicate + timing_shift + fp)`。trainの予測は検出器が学習に使ったクリップ上の値である。候補の `upstream.coverage` は検出器の評価フレームを表し、注釈の判定可否は `annotation_coverage` に記録する。

## VLM入力と教師

`derive_input(window, settings)` は候補を含む時刻列を返す。FPSは有理数ペアで、候補を基準に等間隔の時刻を元フレームに丸める。半フレームで同距離の場合は早い側を選ぶ。視点順・解像度・時間・FPSは `InputSettings` で明示する。`iter_model_frames` が同じ設定をRGBへデコードし、教師のPNGもそのRGBを使う。シートの欄外には視点・相対秒・元フレーム番号が付き、対象時刻に `TARGET` が付く。上流ラベルや正解ラベルの提示は呼び出し側で比較条件として管理する。

候補・窓・教師・予測はそれぞれ `schema_version` を持つ。`schema.py` のPydanticモデルが `model_validate_json` と `model_json_schema` を提供し、kind/subtype の語彙を [ball_event_labels.py](../../tennis_scene/ball_event_labels.py) から検証する。`resolved` は合法なペアを持ち、既存の `unknown/unknown` は接触として扱う。`unresolved` と `no_event` のkind/subtypeは null。VLM予測の `stream_event` は候補時刻を維持した `ball_event_predictions.v1` の解決済みイベントを返す。

`Teacher` は観測ID・視点・相対フレームと秒、時間順、判別に使った観測ID、説明、判定、生成・監査来歴を持つ。学習側に渡した入力のhashを `input_sha256` に、追加観測用に切り出した入力のhashを `teacher_context_sha256` に記録する。後者は `InputSettings(context="teacher_only")` を明示し、各観測にも同じ区分を付ける。`validate_teacher(..., for_training=True)` は train・採用監査・共有入力内の証拠を要求する。判別理由が見える事実だけを参照するかは監査で確認する。

[`sources.from_web_annotation`](sources.py) は `meiji_event_labels.v2` と同じ `clip_id/fps/frames/events/unlabelable` を受け取る。実メディアで確認した視点ごとの `SourceView` と元動画単位で決めたsplitを渡すと、`web_annotation` の候補を返す。公開版のschema名が異なる場合は `label_schema` にその名前を渡す。

## 生成と検証

次のコマンドはリポジトリのルートから実行する。CLIの相対パスはリポジトリのルートを基準にする。`PREDICTION_MANIFEST` は [固定重みのリプレイ](upstream.py) の出力にある `manifest.json`。`PREDICTION_SHA256` には保存済みのSHA-256を指定する。リプレイを再実行する場合は共有training queue経由で `.venv/bin/python -m src.tasks.event_vlm replay --help` にある引数と保存済みパスを使う。

```bash
WINDOW_DATA=data/event_vlm/meiji-v4-short-windows-v1
.venv/bin/python -m src.tasks.event_vlm context
.venv/bin/python -m src.tasks.event_vlm generate \
  --prediction-manifest "$PREDICTION_MANIFEST" \
  --prediction-sha256 "$PREDICTION_SHA256" \
  --output "$WINDOW_DATA" --workers 4
(cd "$WINDOW_DATA" && sha256sum -c --quiet SHA256SUMS)
```

`generate` は新しい版ディレクトリへ書く。版を再生成するときは新規パスを渡す。映像で小さく試す場合は `--clip-id video_000/clip_027` を指定する。生成した版のmanifestは `pilot` と記録される。完全版の `upstream/manifest.json` と全予測を使えば、同じSHA-256を指定して再生成できる。

```bash
.venv/bin/python -m src.tasks.event_vlm sheet \
  --dataset "$WINDOW_DATA" --manifest-sha256 "$WINDOW_MANIFEST_SHA256" \
  --candidate-id video_000/clip_000/oracle_gt/e001 \
  --view cam2 --view cam3 --before-s 1 --after-s 1 --fps 8 --size 480x270 \
  --output outputs/event_vlm/analyze/short_window_contract/example-sheet
.venv/bin/python -m pytest -q -n 0 tests/unit/tasks/event_vlm tests/integration/tasks/event_vlm
```

同じデコード・描画環境、メディア、設定でPNGと入力manifestのhashが再現する。生成物はローカルストレージ管理下の版付きデータセットとして扱う。
