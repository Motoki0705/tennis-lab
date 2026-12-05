# #3506 M4 の tool call での A0 の本番（val 848 件、非思考・思考）（親の指示）

子 issue #3506 の本文が、仕様と受入条件の正本である。根拠は人間の判断（#2750 の issuecomment-7408336993）。

## 先に読むもの

- `src/tasks/event_vlm/evaluation/README.md`（#3474 で main に入った tool call の経路と、M4 の標準の設定）
- `.agents/skills/tennis-meiji-ia/`（SKILL.md と references。gpu キューは `JL/H=1` なので `-n 1`）
- `.agents/skills/tennis-drive/SKILL.md`
- #3388 と #3474 の記録
  - PR #3473、#3477 のコメント
  - knowledge の `event_vlm` のノード 000016〜000029
- サーバーの準備（val の梱包、重み、vLLM の環境）は、#3388 と #3474 のものを使う。
  - 作業ルート `[local path]` にある。
  - 重みを再ダウンロードしない。

## 条件（変えない）

**共通**
- `Qwen/Qwen3.8-27B`、revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`
- tool call の経路（`submit_contact`）と、厳格な採点
- val（848 件）だけ。test は使わず、サーバーにも送らない。

**非思考**
- `enable_thinking=False`、`temperature=0`
- README の標準の設定（同時 8 件、バッチ上限 16,384）

**思考**
- effort `xhigh`、生成上限 65,536、コンテキスト 73,728
- 同時 32 件、バッチ上限 8,192
- MTP なし、seed 0
- `generation_config.json` のサンプリングを使う。
- 上限で終わらなかったものは `truncated` として数える。

**速度**
- 常に最速の構成にする。
- README の標準より速い構成があると見込める場合は、計測の根拠を添えて `needs_parent` で提案する。勝手には変えない。

## 進め方

1. main の HEAD から branch を作る。評価の経路のコードは変えない。
   - 変更が必要になったら、変えずに `needs_parent` で理由を返す。
2. 非思考と思考の、それぞれ 4 件の短い検証を投入する。関門は #3506 の本文のとおり。
   - 停止 token で終わる。
   - `submit_contact` を 1 回だけ呼ぶ。
   - `<[local path]>` の後の区切りが template と一致する（M4 では改行 2 つ）。
   - 特殊 token の残りや繰り返しがない。
   - 関門を満たさなければ、本番に進まずに `needs_parent` で返す。生出力の例を添える。
3. 非思考の本番、思考の本番の順に投入する。
   - 逐次保存と再開を使う。
   - 実行した commit、重みの SHA-256、実際の `SamplingParams` と構造化出力の設定を記録する。

## GPU とサーバー

- 投入は `-n 1`。投入の前に `nvidia-smi` と `bjobs -u all -q gpu` を確かめる。
- 共通の `lsf_job.py` は、ホストの Python 3.6.8 で `_fileobj_to_fd: ValueError` を起こす（改善として登録済み）。
  - #3474 と同じ方法で、監視ラッパーを venv の Python 3.11 で起動する。
  - ホストの Python に戻る静かなフォールバックは入れない。
- 評価の完了から 5 分以内に LSF ジョブが終わらなければ、自分のジョブを `bkill` して記録する。
- GPU は、#3478（M5）と #3445（学習）と共有する。順番は LSF に任せる。
  - #3445 の学習は、評価のジョブの後に投入する決まりである。
  - 他の利用者のジョブを、合計 2 時間待っても GPU が空かない場合は、`needs_parent` で返す。他人のジョブは止めない。
- VPN が切れたら（`meiji_ia.py doctor` が `vpn_unavailable`）、`needs_parent` で返す。
  - 投入済みの LSF ジョブは止めない。

## 記録

- 由来別の指標表を、次の 3 つと並べて作る。
  - #3388 の M4 非思考の自由生成（val 848）
  - #3474 の 64 件の比較
  - 今回の 2 条件
- knowledge の run ノードとグループノードに記録する。
  - 生出力と指標の SHA-256
  - 速度（token/秒、壁時計）
  - ピーク VRAM、GPU 時間
  - 打ち切りの件数
  - 形式エラーの内訳
- 番号の重複は、マージの直前に `kg_validate.py --check-summary --base-ref origin/main` で確かめる。
- コードの変更がないので、記録の PR（`Closes #3506`）を ready にして返す。

## 停止条件

次の場合は、`needs_parent` で返す。
- 関門を満たさない
- コードの変更が必要になった
- VPN が切れた
- GPU が 2 時間空かない（他の利用者のジョブ）
- 上の分岐にない失敗

## 守ること

- 認証情報を、コマンド・ログ・Drive の記録・PR に出さない。
- parent-sessions の `worker-logs/*[local path]` などの運用記録は表示しない。
- 公開する記録では、ホストを `meiji-ia`、個人のパスを `$USER` と書く。
- WSL にはモデルの重みを一切ダウンロードしない。
- 長い待ちは、local job や LSF ジョブで行う。

## 最終メッセージ

次を書く。
- 記録の PR と HEAD
- 2 条件の由来別の指標表（#3388 の自由生成、64 件の比較と並べる）
- 打ち切りと形式エラーの件数
- 速度、ピーク VRAM、GPU 時間
- 生出力と指標の SHA-256
- 未確認の点
- 費用（GPU 時間、セッションの token）
