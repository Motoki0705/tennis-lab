# #3445 M4 の A1 SFT と val 評価（親の指示）

子 issue #3445 の本文が仕様と受入条件の正本。根拠は人間の判断（#2750 の 2026-12-04 のコメント）。

先に読むもの:
- `src/tasks/event_vlm/sft/README.md`（`Release`、`prepare_chat`、`ModelAdapter`、`pack_chats`）
- `src/tasks/event_vlm/vlm_inputs/README.md`
- `.agents/skills/tennis-meiji-ia/`（SKILL.md と references。特に `references/jobs.md` の gpu キューの制約: `JL/H=1` なので `-n 1`）
- `.agents/skills/tennis-drive/SKILL.md`

## 人間の判断（変えない）

- 学習条件は A1（ラベルのみの SFT）だけ。
- 対象は M4（`Qwen/Qwen3.8-27B`、revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`）だけ。
- GPU 時間の上限はない。ただし、他の利用者に配慮する（下の「GPU の使い方」）。
- 評価は val（848 件）だけ。checkpoint の選択も val で行う。test は使わず、サーバーにも送らない。

## #3388 との関係

- #3388（評価パイプラインと A0）は進行中。M4 の A0（非思考モードの本番、思考モード）の GPU ジョブが続いている。
- 評価ランナーのコードは、#3388 の branch `codex/parent-2750-issue-3388-primary` にある。まだ main にも origin にもない。
- このタスクの branch は main から作る。学習のコードは、新しいモジュールに置く（例: `src/tasks/event_vlm/sft/training/`）。
- #3388 が変更しているファイル（`src/tasks/event_vlm/evaluation/`、`sft/adapters.py`、`vlm_inputs/`）は、このタスクでは変えない。
  - 変更が必要になったら、変えずに `needs_parent` で理由を返す。
- 学習したモデルの評価は、#3388 が main に入ってから、main を取り込んで行う。

## 学習の方針（親の決定。根拠と結果を記録する）

**データ**
- train の A1 例（3,349 件）を `prepare_chat(row, "a1", for_training=True)` と `ModelAdapter.encode` の監督ラベルで使う。
- 入力は A0 と同じ規定値: 8 fps、前後 1.0 秒、640×360、`tennis` は `cam0`、`soft_tennis` は `cam0,cam3`。
- chat template は非思考モード。
- train の映像は、val と同じ方法で梱包して Drive に保存し、サーバーに置いて SHA-256 で照合する。test は含めない。

**方式**
- LoRA で、言語モデルの線形層（attention と MLP）に付ける。視覚エンコーダと projector は凍結する。
- 開始の設定は次のとおり。
  - rank 16、alpha 32、dropout 0.05
  - 学習率 1e-4（warmup 3%、cosine）
  - 実効 batch 16（gradient accumulation）
  - 最大 3 epoch
  - BF16、gradient checkpointing
- packing は使わない。`pack_chats` を使う場合は、視覚入力と例の境界が正しいことをテストで示してからにする。
- クラスの重み付けはしない。クラス別の結果を記録する。
- seed を固定して記録する。

**VRAM**
- まず BF16 の LoRA が A100 80GB に batch 1 で載るかを、短い学習で確かめる。
- 載らない場合は、QLoRA（4bit NF4 の基盤 + LoRA）で学習してよい（#2750 の計画が候補に挙げている）。
  - その場合も、評価は BF16 の基盤に adapter を載せて行う。
  - QLoRA を使った事実と理由を記録する。
- QLoRA でも載らない場合は、`needs_parent` で返す。

**checkpoint の選択**
- 各 epoch の終わりに checkpoint を保存する。
- 各 checkpoint を val 全件で評価し、詳細分類の macro-F1（全体）が最も高いものを選ぶ。同点なら大分類の accuracy で決める。
- 学習中の val loss（val の一部）は、補助の記録としてだけ使う。

**追加の試行**
- 最初の設定の結果に、学習不足か過学習がはっきり見える場合に限り、追加の試行をしてよい（学習率か rank を変える）。
- 追加の試行は最大 2 回（最初と合わせて学習は 3 回まで）。それを超える場合は `needs_parent` で返す。
- 変えた理由を記録する。

## GPU の使い方

- #3388 の GPU 作業が終わるまでは、GPU ジョブ（短い学習や VRAM の確認を含む）を投入しない。
  - 実装と、CPU だけでできる準備（データの梱包・転送・照合、依存の導入）は先に進めてよい。
  - GPU の段階に入れる状態になったら、#3388 が閉じているかと、`bjobs -u $USER` に #3388 のジョブがないかを確かめる。
  - #3388 がまだ終わっていなければ、`needs_parent` で「GPU の段階に入れる」と返す。親が #3388 の終了を確かめて再開する。
- 投入は `-n 1`。投入の前に `nvidia-smi` と `bjobs -u all -q gpu` を確かめる。
- 他の利用者に配慮するため、1 つの LSF ジョブは 12 時間以内（`-W`）にする。
  - 学習は checkpoint から再開できるようにし、ジョブを区切って続ける。
  - 区切りごとに 30 分以内の間隔で checkpoint を保存する。
- 再開が正しいことを、短い学習で確かめる。比べるのは、再開の直後の loss と、optimizer・scheduler・乱数の状態。
- 他の利用者の GPU ジョブが待っている（PEND）ときは、続きのジョブを投入して割り込まない。LSF の順番に任せる。
- 合計 2 時間待っても GPU が空かない場合は、`needs_parent` で返す。他人のジョブは止めない。

## サーバー

- 作業ルートは、このタスク専用の `[local path]` にする。
- M4 の重みは、`[local path]` に固定 revision のものがある。再ダウンロードしない。
  - 同じファイルシステム内のハードリンク（`cp -al`）で、このルートのキャッシュに置く。
  - `HF_HUB_OFFLINE=1` で使う。
- WSL にはモデルの重みを一切ダウンロードしない。WSL のテストは、重みを含まないファイルか、小さなダミーモデルで行う。
- peft などの追加の依存は、このルートの環境に入れる。版を固定し、記録する。

## 評価

- #3388 が main に入ったら、main を取り込んで、#3388 の評価ランナーで評価する。
- A0 の M4 非思考モードと同じ条件で評価する。
  - 入力と質問文（A1）
  - vLLM の標準の chat 生成、`temperature=0`、`max_tokens=1024`
  - 厳格な採点
- adapter の載せ方:
  - vLLM の LoRA 読み込みがこのモデル（視覚言語）で使えるなら、それを使う。
  - 使えなければ、BF16 の重みに adapter を統合して評価する。統合した重みは評価の後に消し、adapter は残す。
  - どちらの方法かを記録する。
- 由来別の指標を、A0（M4 非思考）と同じ表に並べる。

## 停止条件

次の場合は、作業を止めて `needs_parent` で返す。そのときに観測した結果と、親に必要な判断を書く。

- VPN が切れて SSH できない
- GPU を 2 時間待っても空かない
- #3388 の GPU 作業が終わる前に GPU の段階に入れる状態になった
- QLoRA でも載らない
- 学習を 3 回より多く行いたくなった
- #3388 が変更しているファイルを変えたくなった
- 上の分岐にない失敗

## 守ること

- 認証情報を、コマンド・ログ・Drive の記録・PR に出さない。
- parent-sessions の `worker-logs/*[local path]` などの運用記録は表示しない。
- 公開する記録では、ホストを `meiji-ia`、個人のパスを `$USER` と書く。
- 長い待ちは local job や LSF ジョブで行う。

## 返すもの

ready PR（`Closes #3445`）にして、`done` で返す。pre-commit、関連 pytest、push 前規約テストを通す。knowledge の run ノードを記録する（番号の重複は、マージの直前に `kg_validate.py --check-summary --base-ref origin/main` で確かめる）。

最終メッセージに書くもの:
- HEAD
- 学習の設定（LoRA の対象、rank、学習率、epoch、batch、seed、BF16 か QLoRA か）
- 学習 token 数、GPU 時間、ピーク VRAM
- 選んだ checkpoint と選んだ理由
- A0 と A1 の由来別の指標表
- adapter の保存先と SHA-256
- 生出力と指標の SHA-256
- 未実施の条件とその理由
- 費用（GPU 時間、セッションの token）
