# Open WebUI で Event VLM を比較する

Open WebUI **0.14.0** のチャット内で A1 のイベントと比較条件を選びます。
1回の送信で、選んだモデルが同じサンプルを処理します。M2 の4モデルは共有ベース LoRA
で配信し、M4・M5 は保存済み A1 val 評価を読み出します。M2 では自分の動画を添付して質問を続けられます。

## 1. 環境とデータを用意する

リポジトリのルートから作業します。設定の生成には `jq` を使います。
[プロジェクトの導入手順](../../../../../docs/installation/README.ja.md)
で `.venv` を準備し、[vLLM の実行環境](../engine/README.md#実行環境)を別に用意します。
E: の登録済み `ckpt/` と `data/`、A1 の短窓・Web 映像、M4・M5 の
保存済み `raw.jsonl` が必要です。重みの取得と照合は[配信の登録簿](../README.md)、
リプレイの取得元と `m4/raw.jsonl`、`m5/raw.jsonl` の配置は
[gateway の手順](../engine/README.md#gateway-を起動する)に従います。

```bash
RUN_ROOT="$PWD/outputs/event_vlm/serving/open-webui"
WEBUI_ENV="$RUN_ROOT/venv"
mkdir -p "$RUN_ROOT"
uv venv --python 3.12 "$WEBUI_ENV"
uv pip install --python "$WEBUI_ENV/bin/python" --torch-backend cpu 'open-webui==0.14.0'
uv pip check --python "$WEBUI_ENV/bin/python"
```

## 2. gateway を起動する

`MIRROR` に登録済みの `ckpt/` と `data/` がある E: の正本の絶対パスを指定します。
`REPLAYS` には配置済みリプレイの親ディレクトリの絶対パスを指定します。
下のコマンドで `engine.json` と `gateway.json` を用意します。
gateway は vLLM の準備が出来る前から起動できるので、UI の設定を先に済ませられます。

```bash
RUN_ROOT="$PWD/outputs/event_vlm/serving/open-webui"
REGISTRY="$PWD/src/tasks/event_vlm/serving/registry/mvp.json"
MIRROR=/abs/path/to/tennis-lab-mirror
REPLAYS=/abs/path/to/replays

(
  set -euo pipefail
  if [[ "$MIRROR" != /* || ! -d "$MIRROR/ckpt" || ! -d "$MIRROR/data/event_vlm" ]]; then
    printf 'MIRROR に登録済み ckpt/ と data/event_vlm/ のある絶対パスを指定してください。\n' >&2
    exit 1
  fi
  if [[ "$REPLAYS" != /* || ! -r "$REPLAYS/m4/raw.jsonl" || ! -r "$REPLAYS/m5/raw.jsonl" ]]; then
    printf 'REPLAYS に M4・M5 の raw.jsonl が揃った絶対パスを指定してください。\n' >&2
    exit 1
  fi
  jq -n --arg registry "$REGISTRY" --arg ckpt "$MIRROR/ckpt" \
    '{schema_version:1, registry:$registry, checkpoint_root:$ckpt}' \
    > "$RUN_ROOT/engine.json"

  jq --arg data "$MIRROR/data" --arg replays "$REPLAYS" \
    --arg run "$RUN_ROOT" --arg knowledge "$PWD/knowledge" \
    '. + {port:8000, data_root:$data, a1_inputs:($data+"/event_vlm"),
          knowledge_root:$knowledge, replay_root:$replays,
          lease:($run+"/engine-ready.json"), journal:($run+"/requests.jsonl"),
          previews:($run+"/previews")}' \
    "$RUN_ROOT/engine.json" > "$RUN_ROOT/gateway.json"

  .venv/bin/python -m src.tasks.event_vlm.serving.gateway --config "$RUN_ROOT/gateway.json"
)
```

## 3. Open WebUI を接続する

別端末で管理者用のパスワードを入力して起動します。`DATA_DIR` はこの比較用の
チャット・設定を保持するディレクトリです。

```bash
RUN_ROOT="$PWD/outputs/event_vlm/serving/open-webui"
read -rsp 'Open WebUI 管理者のパスワード: ' WEBUI_ADMIN_PASSWORD
printf '\n'
REPO_ROOT="$PWD"
(
  umask 077
  cd "$RUN_ROOT" || exit 1
  WEBUI_ADMIN_EMAIL=event-vlm@example.test WEBUI_ADMIN_PASSWORD="$WEBUI_ADMIN_PASSWORD" \
    PYTHONPATH="$REPO_ROOT" DATA_DIR="$RUN_ROOT/webui-data" CUDA_VISIBLE_DEVICES= \
    WEBUI_AUTH=true ENABLE_SIGNUP=false ENABLE_OLLAMA_API=false ENABLE_OPENAI_API=true \
    OPENAI_API_BASE_URLS=http://127.0.0.1:8000/v1 OPENAI_API_KEYS=tennis-lab-local \
    DEFAULT_INTERFACE_SETTINGS='{"widescreenMode":true}' \
    OFFLINE_MODE=true HF_HUB_OFFLINE=1 ENABLE_VERSION_UPDATE_CHECK=false \
    RAG_EMBEDDING_MODEL_AUTO_UPDATE=false RAG_RERANKING_MODEL_AUTO_UPDATE=false \
    ENABLE_TITLE_GENERATION=false ENABLE_TAGS_GENERATION=false \
    ENABLE_FOLLOW_UP_GENERATION=false ENABLE_AUTOCOMPLETE_GENERATION=false \
    ENABLE_CONTEXT_COMPACTION=false \
    "$RUN_ROOT/venv/bin/open-webui" serve --host 127.0.0.1 --port 45881
)
unset WEBUI_ADMIN_PASSWORD
```

Open WebUI が `http://127.0.0.1:45881/health` に応答してから、別端末で
プロンプト・フィルター・モデル名と来歴を登録します。同じ管理者パスワードを
使います。来歴のリンク先は [knowledge Web UI](../../../../../knowledge/webui/README.md)
です。例えば導入済みの knowledge Web UI は `cd knowledge/webui` で
`npm run dev -- --hostname 127.0.0.1 --port 3000` として起動できます。別ポートを
使う場合は `install` の `--knowledge-url` に指定します。

```bash
RUN_ROOT="$PWD/outputs/event_vlm/serving/open-webui"
.venv/bin/python -m src.tasks.event_vlm.serving.ui_plugins \
  --gateway-config "$RUN_ROOT/gateway.json" install --email event-vlm@example.test
```

### 導入済み環境を更新する

更新版の checkout から、既存の `gateway.json` を使って gateway を再起動します。Open WebUI も
既存の venv と `DATA_DIR` を使い、`PYTHONPATH` に更新版の checkout を指定して再起動します。
別 checkout に移した場合は `gateway.json` の `registry` と `knowledge_root` を確認してください。
両方の起動後に上記の `install` を実行すると、フィルターとプロンプトを更新します。
ブラウザを再読込して `/samples` を送信すると、選択画面を開けます。

## 4. vLLM を予約して比較する

別端末のリポジトリルートで、共有 training queue のワーカーを確認してから予約します。
未起動ならリポジトリにある CLI で起動します。WSL2 では物理 D: を `/mnt/d` に
マウントし、入場に必要な空き容量を用意します。
[D: の容量保護](../../../../../.agents/ops/d_capacity/README.md)

```bash
(
  set -euo pipefail
  RUN_ROOT="$PWD/outputs/event_vlm/serving/open-webui"
  queue_git_dir="$(git rev-parse --path-format=absolute --git-common-dir)"
  export TRAINING_QUEUE_DIR="$(dirname "$queue_git_dir")/.training_queue"
  QUEUE=.agents/skills/training-queue/scripts/training_queue.sh
  queue_status="$(bash "$QUEUE" status)"
  if ! grep -q '^worker: RUNNING' <<< "$queue_status"; then
    bash "$QUEUE" start --idle-timeout 2147483647
  fi
  queue_status="$(bash "$QUEUE" status)"
  printf '%s\n' "$queue_status"
  grep -q '^worker: RUNNING' <<< "$queue_status" || exit 1
  .venv/bin/python -m src.tasks.event_vlm.serving.engine enqueue \
    --plan "$RUN_ROOT/engine.json" --lease "$RUN_ROOT/engine-ready.json" \
    --duration 600 --port 8001
)
```

`--duration` は重みの照合と起動も含む秒数です。`engine-ready.json` が出てから
M2 の比較を送信してください。待機理由は同じ共有キューの `list --schedule` で確認できます。
制限時間でエンジンが止まったら予約し直します。

1. `install` が表示した URL をブラウザで開き、管理者アカウントでサインインします。
   サインイン後、必要に応じてモデル付きの URL をもう一度開きます。モデルの組み合わせを
   変えるときは上部のモデルセレクターの **Compare** を使います。A1 train は M2 の4件、
   A1 val は M4・M5 も選べます。
2. 入力欄に `/samples` を送信します。プロンプトメニューからは `/event-vlm-picker` の
   **Event VLM サンプル選択**を選んで送信できます。先頭のモデル列に選択画面が開きます。
   split、種目、クリップを選ぶと、登録簿のイベントがクリップ先頭からの時刻順に並びます。
   リプレイを含む比較では `val` を選べます。`train` を比較するときは **Compare** から
   リプレイを外し、選択画面を開き直してください。
   出所と教師ラベルを見てイベントを選べます。**教師ラベルを隠す**で一覧のラベル表示を切り替えます。
3. **このイベントで比較**を押し、Open WebUI の確認ダイアログで送信します。
   既定では評価時の条件を使います。各列に回答・教師ラベル・厳格採点、条件と入力映像が出ます。
   1・2カメラはカメラごとの動画、3カメラは横1×3、4カメラは2×2で再生します。
   リプレイを含む各列にカメラ順が出ます。左上のカメラ番号は表示用で、モデルには番号を
   入れる前の映像が渡ります。列を選んで **来歴** を押すと、その回答の
   配信重みの形式とSHA-256、ベース、手法、データ、checkpoint、
   knowledge のリンクまたは **knowledge未記録** を確認できます。
   画面の幅に収まらない列は、比較欄を横にスクロールして確認できます。
4. 思考、上流kindの提示、回答形式を変えるには、選択画面の **比較条件** を開きます。M2 に実際に適用した
   条件が回答に付き、評価既定から変わった応答は **非評価条件** と `custom-…` が付きます。
   思考テキストは Open WebUI の折り畳み欄で読みます。上流検出結果があるサンプルで
   上流kindを提示できます。上流検出結果のないサンプルに指定すると **上流kind未対応** が出ます。
   M4・M5 は **リプレイ（保存条件）** で表示し、明示した条件には **リプレイでは未対応** が出ます。

手入力で比較するには `/sample val <サンプルID>` を送るか、`/event-vlm` の
**Event VLM サンプル比較**フォームにデータセット・split・サンプルID・条件を入力します。
サンプルIDをコピーする場合は登録済みの一覧を使えます。

```bash
.venv/bin/python -m src.tasks.event_vlm.serving.ui_plugins \
  --gateway-config "$RUN_ROOT/gateway.json" samples --split val
```

画面と照合する要求・応答は `$RUN_ROOT/requests.jsonl` にあります。gateway と Open WebUI は
それぞれ起動端末の Ctrl+C で停止します。

## 5. 添付した動画について会話する

1. 通常の新しいチャットで M2 のモデルを選びます。**Compare** で M2 の4モデルまで並べられます。
   標準の添付ボタンから数秒の動画を1本選び、アップロードの完了を待ちます。
   `video/*` として保存された動画を読み取ります。入力例は H.264 の SDR MP4 です。
   添付サイズは64 MiB以下で、動画ストリームは1本です。
2. 質問をそのまま送ると、冒頭の2秒・8 fps・640×360を使います。条件を指定するときは、動画を添付した状態で
   `/video` を送ります。先頭の M2 列の設定画面で開始秒数、区間の長さ（最長4秒）、fps、解像度、思考を選びます。
   **学習プロンプト**を選ぶと、開始秒数の代わりに判定する瞬間を指定します。最も近い元フレームの前後から
   区間を取り、実際に選ばれるフレーム数と時刻、入力 token の目安を表示します。
3. **チャット入力欄に反映**を押し、入力欄で質問を書いて送ります。1行目の `/video-chat` は設定の記録です。
   その下の学習プロンプトをそのまま送ると **学習プロンプト**、本文を編集すると **自由プロンプト** と表示されます。
   学習プロンプトはテニスの A1 と同じ本文と回答形式を使います。
4. 次の質問は同じチャットで普通に送ります。モデルには最初の動画と、そのモデルとの質問・回答の履歴が届きます。
   入力設定や動画を変えるときは新しいチャットを開きます。M4・M5 の列では **自由会話は未対応** が出ます。
5. 各回答の入力映像と **入力設定・来歴** から、実際のフレーム、動画の SHA-256、来歴、プロンプトと生成条件を確認できます。
   生成は既定で greedy です。回答には実際の生成方式（greedy またはサンプリング）と登録条件との一致を表示します。
   **非評価条件** の詳細には、異なる設定の登録値と適用値が出ます。
   gateway は生成前にフレームと全文を vLLM でレンダリングし、出力予約を含めて 8,192 token 以内かを確認します。
   超過時は質問や出力予約を短くするか、新しいチャットで動画の区間・fps・解像度を下げます。

`requests.jsonl` の `route: video_chat` には、条件と回答、vLLM に渡した質問・回答の履歴、動画データ部のハッシュが記録されます。
元動画は Open WebUI の `DATA_DIR`、カメラ番号付きのプレビューは gateway の `previews` に保存されます。

## 拡張

フィルターは Open WebUI のフォーム、チャット内の埋め込み、モデル情報、動画プレーヤーを使います。
埋め込みは gateway が `/samples` から配信し、候補は登録簿の固定 A1 train・val から読みます。
[比較リクエストの変換](comparison.py)は Open WebUI の API を使わないため、
別のクライアントからも同じ gateway 契約を使えます。BLCS・PLCS への展開では、
それぞれの推論入力をサンプルIDで再現する契約と、再生に使う成果物の形式を先に決めます。
