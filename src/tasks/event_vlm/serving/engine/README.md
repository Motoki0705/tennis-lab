# ローカル配信と忠実度照合

## 実行環境

repo の `.venv` は gateway とデータの組み立てに使う。WSL2 の RTX 5060 Ti 用の
[vLLM 0.34.0 CUDA 13.0 wheel](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)
は、worktree の外の `~/.local/share/tennis-lab/vllm-0.34.0` に入れる。

```bash
VLLM_ENV="$HOME/.local/share/tennis-lab/vllm-0.34.0"
uv venv --python 3.12 "$VLLM_ENV"
uv pip install --python "$VLLM_ENV/bin/python" --torch-backend cu130 \
  'vllm==0.34.0' av 'omegaconf==2.4.1rc2' 'scipy==1.17.1'
uv pip check --python "$VLLM_ENV/bin/python"
```

登録簿が指定した配信用の重みを用意する。未学習 M2 の Hub revision
は `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`。ローカルの registry に記したパスと
SHA-256 を `verify_weights` で照合してからエンジンが起動する。 [登録簿と重み準備 #4068](https://github.com/Motoki0705/tennis-lab/issues/4068)

## エンジンを予約する

`engine.json` では登録簿と [E: の checkpoint root](../README.md#e-の正本を配信元に指定する)
を指定する。gateway にも同じ登録簿と checkpoint root を渡す。

```json
{
  "schema_version": 1,
  "registry": "/path/to/mvp.json",
  "checkpoint_root": "/path/to/ckpt"
}
```

`weight_format` の既定は `lora` で、未学習 M2 と3つの adapter を同じプロセスで配信する。
`models` に ID を列挙すると配信するモデルを指定できる。
統合重みを使うときは `"weight_format": "bf16"` と `"models": ["m2-base"]` のように
1モデルを明示する。
`lora-training-base` は `m2-grpo-runA-e01` とその起点の統合混合SFTモデルを配信する。
MVP のモデルごとの許可形式と起動時の最大長、動画、parser、LoRA の設定は
[profiles.json](profiles.json) にある。追加モデルのプロファイルは
[モデルの登録手順](../README.md#モデルcheckpointデータセット版を追加する)を参照。

```bash
.venv/bin/python -m src.tasks.event_vlm.serving.engine enqueue \
  --plan "$RUN_ROOT/engine.json" --lease "$RUN_ROOT/engine-ready.json" \
  --duration 600 --port 8001
```

GPU の排他枠 `all` を共有 queue に予約する。起動処理は稼働中の排他 job の
プロセスグループを確認する。制限時間には重みの照合と起動を含み、期限に達した時点の
照合プロセスを停止する。`engine_ready` の時点で `127.0.0.1:8001` が開き、制限時間で
稼働中の vLLM に TERM が送られる。
queue は同じプロセスグループの終了を確認して枠を解放する。開始・停止と SHA-256 は
queue ログに記録される。`engine-ready.json` は gateway が同じ vLLM を識別するために使う。
LoRA の照合には起動時に検証したファイルごとの SHA-256 が必要なので、更新後は起動中の
LoRA エンジンを再起動して新しい `engine-ready.json` を発行する。
gateway は vLLM 0.34.0 の `--enable-scale-out` で使える
`/v1/chat/completions/render` で、生成前に展開済みの入力 token 数を確認する。

## gateway を起動する

```json
{
  "schema_version": 1,
  "registry": "/path/to/mvp.json",
  "checkpoint_root": "/path/to/ckpt",
  "data_root": "/path/to/data",
  "a1_inputs": "/path/to/data/event_vlm",
  "knowledge_root": "knowledge",
  "replay_root": "/path/to/replays",
  "lease": "/path/to/run/engine-ready.json",
  "journal": "/path/to/run/requests.jsonl",
  "previews": "/path/to/run/previews",
  "port": 8000
}
```

`a1_inputs` は SFT リリースが参照する明治の短窓の親ディレクトリ。上の設定で A1 と
リプレイを起動できる。DB QA は要求された split の素材を解決し、素材やローダーが
未設定の場合はその要求に `dataset_unavailable` を返す。

固定 JPEG は `db_qa_bundles` に `train` または `val` ごとの `root` と manifest の
`sha256` を指定する。[#4021 の bundle ローダー](https://github.com/Motoki0705/tennis-lab/pull/4021)
が必要。カメラ動画を直接使う場合は、bundle を指定しない split に対して
`db_qa_raw_videos` を設定する。この経路の応答とログは `input_media: raw-mp4` と
条件名の `/db-qa-raw-mp4` で識別できる。指定した bundle が使えない場合は要求にエラーを返す。

`replay_root/m4/raw.jsonl` は #3506 の非思考 val 全件、`replay_root/m5/raw.jsonl` は
#3478 の思考 val 全件。Drive の場所は各 knowledge ノードに記載されている。ロード時に
そのノードの SHA-256 を照合する。リプレイだけを使うときは `live_models` を `[]` にする。

- M4 の非思考 run。[knowledge](../../../../../knowledge/nodes/event_vlm/000030-run-i3506-m4-nonthinking-tool-val848.md)
- M5 の思考 run。[knowledge](../../../../../knowledge/nodes/event_vlm/000037-run-i3478-m5-thinking-tool-val848.md)

```bash
.venv/bin/python -m src.tasks.event_vlm.serving.gateway --config "$RUN_ROOT/gateway.json"
```

別の端末で `curl http://127.0.0.1:8000/v1/models` を実行すると登録モデルを確認できる。

クライアントの API base URL は `http://127.0.0.1:8000/v1`。チャット欄に
`/sample val <sample_id>` を送る。別の登録データセットは
`/sample <dataset_id> <split> <sample_id>` で選ぶ。サンプルに対する1回の比較として
受け付ける。DB QA では `meiji-db-qa-v2-3696` を指定する。

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"m2-base","messages":[{"role":"user","content":"/sample val video_000/clip_023/oracle_gt/e025"}],"stream":false}'
```

条件を変えるときは `tennis_lab` に `enable_thinking`、`show_upstream_kind`、
`answer_format`、`temperature`、`top_p`、`top_k`、`seed`、`max_new_tokens` を指定する。
`answer_format` は A1 で `free`・`clarified`・`tool_call` を受け付ける。DB QA の列挙・
件数・秒数の設問は `free`。応答の末尾および `tennis_lab` と JSONL log に条件名が入る。
配信形式も同じ箇所に記録し、リプレイは `replay` と表示する。
`stream:true` で SSE を使う。思考は `reasoning_content`、採点と映像リンクは `content`
に入る。モデルが受け取った RGB フレームの時刻を使い、動画アイテムごとに MP4 を配信する。

## 照合

下記の設定を `measure.json` に保存して、エンジンの `enqueue` に
`--measure "$RUN_ROOT/measure.json"` を追加する。計測は同じ排他 GPU job で実行する。

```json
{
  "schema_version": 1,
  "gateway": "/path/to/run/gateway.json",
  "output": "/path/to/run/fidelity",
  "models": ["m2-base"],
  "suite": "golden",
  "references": "/path/to/references"
}
```

`golden` は [固定10件](../golden.json) の既定条件を、オンライン経路の実際の prompt ID と
`LLM.chat` のオフライン renderer で比較する。出力には候補ごとの入力長、不一致の token
位置、教師と生成出力、重みの SHA-256、VRAM、ローカルファイルの論理バイト数が入る。
10件の照合には固定した DB QA val の JPEG bundle が必要。DB QA を省く構成では
`"suite": "golden-a1"` で同じ固定セットの A1 8件を照合する。
`startup_seconds` は重み照合の開始から待受確認まで、`process_to_first_response_seconds`
は vLLM プロセスの起動から各モデルの最初の生成応答まで、`first_request_seconds` は
その要求の送信から応答までの秒数を表す。共通ベースの LoRA は同じプロセスでモデルを
順に測る。RL の greedy 出力は温度を0にした追加の条件で取得する。

`parity64` は A1 val の64件を評価コードの既定の方法で選ぶ。`references` に
`m2-base/raw.jsonl` と `m2-a1-e03/raw.jsonl` を配置する。参照は knowledge の
`run-i3585-m2-a0-nonthinking-tool-val848` と
`run-i3585-m2-a1-nonthinking-tool-val848` の epoch-03。BF16 の計測で出力する2つの JSONL を
既存の `evaluation compare` に渡せる。照合 JSON には厳格採点の不一致 ID も入る。
共通ベース LoRA の計測では、配信側の raw に LoRA の SHA-256 を記録し、統合 BF16 の
保存出力と同じ入力条件の厳格判定・生出力を照合する。

```bash
.venv/bin/python -m src.tasks.event_vlm.serving.engine compare-formats \
  --output "$RUN_ROOT/formats.json" "$RUN_ROOT"/*/*-golden.json
```

配信形式の比較は同じモデルの BF16 記録を基準にする。L0 の配信重みの固定と、BF16 と
同じ SHA-256 かを別々に記録する。L3 は厳格採点と生出力の一致件数を記録する。
