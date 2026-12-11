# 詳細イベント分類の入力契約

生成済み completion の RL 前評価は [RL readiness 評価仕様](rl_readiness/README.md) を参照する。

試合のクリップ映像と `ai_annotation/ball_events/` の注釈から、候補ごとに 1920×1080・60000/1001 fps の最大窓を作る。採用済み620件を `oracle_gt`、coverage-r2 の固定ピークを `upstream_pred` として同じ契約で保存する。教師生成・学習・評価は `derive_input` で選んだ元フレームと視点を使う。

| 成果物 | 内容 |
| --- | --- |
| `candidates.jsonl` | 候補ID、clip、split、由来、元フレーム、各視点の元PTSとtime base。既知の注釈ID・ラベルと、該当する上流ピーク・照合結果を含む |
| `windows.jsonl` | 候補IDで結合する最大窓。元フレーム範囲、元と窓のPTSクロック、各映像の相対パス・SHA-256 |
| `labels/` | 採用注釈と除外注釈の根拠・来歴、判定不能区間 |
| `upstream/` | 69本の元フレームごとの確率と、事前学習・融合重み、保存済みtest予測のpin |
| `matches.json` | split別の照合内訳、予測ごとの対応、独立したFN一覧 |
| `manifest.json` と `SHA256SUMS` | 入力・コード・エンコーダ設定・出力一覧の固定と、全保存ファイルの照合 |
| [教師層](teacher/README.md) | train候補の盲検生成、裁定、独立監査、採否台帳と学習用教師 |
| [SFTデータセット](sft/README.md) | 明治V4とWebの統合、A1/A2形式、4モデルのtokenとloss検証 |
| [分析DB由来QA](db_qa/README.md) | 分析DBからの全12種動画QA自動生成、2〜4カメラ連結レイアウト、均衡サンプリングと型付き採点 |
| [VLM評価](evaluation/README.md) | val 推論、生出力の保存・再採点、バッチ速度と照合 |

## 最大窓の前後長

最大窓は候補の前 **2秒**、後 **3秒**。秒を元FPSでフレームへ換算して切り下げ、候補を含む半開区間にする。先頭・末尾はclip境界で切り、各候補の元フレームを保存する。

窓長の選定には `evaluation/splits.json` の train 47クリップ・414イベントを使った。`context` コマンドはこのsplitの注釈だけを読み込む。下表は元フレーム単位。分位点は並び替え後の添字を切り下げた値で、中央値は2点の平均を許す。

| trainの観測区間 | n | 中央値 | p90 | 最大 |
| --- | ---: | ---: | ---: | ---: |
| 採用された隣接イベント間 | 367 | 40 | 84 | 829 |
| サーブ注釈の確認区間の前方 | 60 | 18 | 18 | 26 |
| サーブから次のネット接触またはバウンド | 60 | 43 | 83 | 89 |
| ネット接触の直前の打球から接触 | 21 | 24 | 43 | 52 |
| ネット接触から次に注釈されたバウンド候補 | 21 | 24 | 30 | 80 |
| ネット注釈の確認区間の後方 | 21 | 68 | 120 | 927 |
| サービスレットから次のサーブ | 2 | 704.5 | 500 | 909 |

次のバウンド候補にはV4の除外記録も含めた。由来は `context.json` に残る。前2秒は119フレームで、trainの隣接接触間隔のp95（101フレーム）までを含む。cam2・cam3のtrain映像を12フレーム間隔で確認した。clip_000 f132の上手サーブはf60付近で立ち位置を変え、f96付近でトスに入った。clip_039 f613の下手サーブはf541付近に前傾し、f565付近にラケットを後方へ伸ばした。前2秒は両例の約1.2秒前の準備を含む。

後3秒は179フレームで、trainの次のバウンド候補の最大80フレームを含み、ネット接触21件中19件で注釈の後方確認区間を収める。残るtrainのサービスレット2件の次のサーブは接触から500・909フレーム後にあり、再試行の確認が必要なら `unresolved` を使える。クリップ境界では利用できる元映像の範囲まで含める。

各視点の固定入力バイトと元フレーム／PTSを確認する。H.264の固定設定で窓の開始フレームを独立デコード可能にして、同じclip・視点を一度だけエンコードする。出力MP4はフレームを間引かず、各窓のPTSを0にそろえる。同じclipで範囲が完全に一致する候補は映像ファイルを共有する。窓フレーム `k` の元フレームは `source_start + k`。対応するPTSはそれぞれの `first_pts + frame * pts_step` で求め、時刻へ変換するときは対応する time base を使う。

## 候補照合とsplit

coverage-r2 Shared seed 42 は [#2712](https://github.com/Motoki0705/tennis-lab/issues/2712) の L 対照を使う。公開済みtest 11本のピークを再現し、train・valを含む69本を同じ重みと全長特徴で推論する。試合の47/11/11 splitに揃え、clip内の近接窓と各視点を同じsplitへ置く。元収録のclip時間範囲とカメラごとの物理フレーム範囲も照合する。

確率0.5以上、同クラスのピーク間隔3フレーム。共通の `score_clip` で元フレーム±2のクラス別1対1照合を行い、結果を `score_clip_outcome` に記録する。certain/probableの既知接触はcoverageにかかわらず一次照合する。共通採点でcoverage外、uncertain近傍（当該kind）、unknown近傍（全kind）となったピークは `unscored` を保持する。

共通採点のFPには順に、同kind・±2フレームで照合済みGTに重なる `duplicate`、未照合GTへの別kind・±2フレームの `misclassified`、同kind・3〜5フレームの `timing_shift` を付ける。誤分類と時刻ずれの参照も1対1で、一次照合に失敗した既知接触はFN一覧に残る。残ったFPのうち、V4の同kind除外注釈から±2フレームにある候補には `excluded_v4_contact` を付けてV4の集計から外す。その他のFPには `fp` を付ける。近傍の採用注釈IDと除外注釈のID・元kind・フレームを候補に記録し、除外理由は `labels/` からたどれる。

`matches.json` は共通採点とV4の候補診断を記録する。V4の非TP割合は `(misclassified + duplicate + timing_shift + fp) / (tp + misclassified + duplicate + timing_shift + fp)`。trainは検出器が学習に使ったクリップ上の値である。候補の `upstream.coverage` は検出器の評価フレームを表し、注釈の判定可否は `annotation_coverage` に記録する。

## VLM入力と教師

`derive_input(window, settings)` は候補を含む時刻列を返す。FPSは有理数ペアで、候補を基準に等間隔の時刻を元フレームに丸める。半フレームで同距離の場合は早い側を選ぶ。視点順・解像度・時間・FPSは `InputSettings` で明示する。`iter_model_frames` が同じ設定をRGBへデコードし、教師のPNGもそのRGBを使う。シートの欄外には視点・相対秒・元フレーム番号が付き、対象時刻に `TARGET` が付く。上流ラベルや正解ラベルの提示は呼び出し側で比較条件として管理する。

候補・窓・教師・予測はそれぞれ `schema_version` を持つ。`schema.py` のPydanticモデルが `model_validate_json` と `model_json_schema` を提供し、kind/subtype の語彙を [ball_event_labels.py](../../tennis_scene/ball_event_labels.py) から検証する。`resolved` は合法なペアを持ち、既存の `unknown/unknown` は接触として扱う。`unresolved` と `no_event` のkind/subtypeは null。VLM予測の `stream_event` は候補時刻を維持した `ball_event_predictions.v1` の解決済みイベントを返す。

`find_window` の既定と `sheet`・`render_frame_sheets` はtrain専用で、val/testは描画前に拒否する。VLM評価で窓を参照する場合は `find_window(..., for_training=False)` と `derive_input`・`iter_model_frames` を使う。

`Teacher` は観測ID・視点・相対フレームと秒、時間順、判別に使った観測ID、説明、判定、生成・監査来歴を持つ。学習側に渡した入力のhashを `input_sha256` に、追加観測用に切り出した入力のhashを `teacher_context_sha256` に記録する。追加観測は `InputSettings(context="teacher_only")` と観測の `context` で明示する。

`validate_teacher(..., for_training=True)` はtrainと採用監査を要求し、観測・時系列・判別根拠を実際の共有入力の視点・フレーム・設定に限定する。確定判定は既知GTのkind/subtypeに一致する必要がある。uncertainのGT・時刻ずれ・除外注釈に基づく通常判定は `unresolved` とする。`no_event` の採用対象は、coverage内の共通採点FPかつ候補診断FPで、近傍に採用・除外注釈がない候補。ポイント外の接触は除外注釈の来歴を保持して保留する。GTの疑義は #3142 の `label_issue` に記録する。

[`sources.from_web_annotation`](sources.py) は[公開済みWeb部分版](web_events/README.md#publish-a-stopped-campaign)のrootとmanifestのSHA-256を受け取る。指定したsplitの用途・行・ラベル本文を照合してから `web_annotation` の候補を返す。testは `evaluation_only` で、学習の入口では拒否する。

Webの `SourceView` には準備台帳の表示順PTSと最終フレームの表示時間を `PresentationClock` で渡す。`inspect_view(..., presentation_clock=...)` で元映像のPTSと照合する。`presentation_span` は保存PTSで窓の境界を決め、`materialize_view` は同じPTS差分と表示時間を保ったまま窓の先頭を0にそろえる。`derive_input` はPTSに基づいてサンプリングし、実際に選んだフレームの相対時刻を返す。

## 生成と検証

次のコマンドはリポジトリのルートから実行する。CLIの相対パスはリポジトリのルートを基準にする。`PREDICTION_MANIFEST` は [固定重みのリプレイ](upstream.py) の出力にある `manifest.json`。`PREDICTION_SHA256` には保存済みのSHA-256を指定する。リプレイを再実行する場合は共有training queue経由で `.venv/bin/python -m src.tasks.event_vlm replay --help` にある引数と保存済みパスを使う。

```bash
WINDOW_DATA=outputs/event_vlm/short_windows
.venv/bin/python -m src.tasks.event_vlm context
.venv/bin/python -m src.tasks.event_vlm generate \
  --match data/tennis_multiview/matches/match_001 \
  --prediction-manifest "$PREDICTION_MANIFEST" \
  --prediction-sha256 "$PREDICTION_SHA256" \
  --output "$WINDOW_DATA" --workers 4
(cd "$WINDOW_DATA" && sha256sum -c --quiet SHA256SUMS)
```

`generate` は新しい版ディレクトリへ書く。版を再生成するときは新規パスを渡す。映像で小さく試す場合は `--clip-id match_001/clip_027` を指定する。生成した版のmanifestは `pilot` と記録される。完全版の `upstream/manifest.json` と全予測を使えば、同じSHA-256を指定して再生成できる。

#2750 が比較に使う固定リプレイ・短窓・教師・SFTは保存時のクリップIDを持つ。リプレイの読み取りと評価除外は、対象の試合とクリップを明示した対応表を使う。この例外は #2750 の比較が完了し、固定成果物を作り直すときに解除する。

```bash
.venv/bin/python -m src.tasks.event_vlm sheet \
  --dataset "$WINDOW_DATA" --manifest-sha256 "$WINDOW_MANIFEST_SHA256" \
  --candidate-id match_001/clip_000/oracle_gt/e001 \
  --view cam2 --view cam3 --before-s 1 --after-s 1 --fps 8 --size 480x270 \
  --output outputs/event_vlm/analyze/short_window_contract/example-sheet
.venv/bin/python -m pytest -q -n 0 tests/unit/tasks/event_vlm tests/integration/tasks/event_vlm
```

同じデコード・描画環境、メディア、設定でPNGと入力manifestのhashが再現する。生成物はローカルストレージ管理下の版付きデータセットとして扱う。
