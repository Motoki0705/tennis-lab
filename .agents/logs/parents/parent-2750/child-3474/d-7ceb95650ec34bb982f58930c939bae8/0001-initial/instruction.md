# #3474 tool call による回答のハーネスと 64 件の検証（親の指示）

子 issue #3474 の本文が、仕様と受入条件の正本である。根拠は 2 つ。
- 人間の判断: #2750 の 2026-12-04 のコメント
- 調査の記録: #3470 の https://github.com/Motoki0705/tennis-lab/issues/3470#issuecomment-7398371310 。版・parser・境界の注意点はここにある。

## 先に読むもの

- #3388 の draft PR #3473 の本文と、branch `codex/parent-2750-issue-3388-primary`。このタスクの worktree は、その HEAD から作られている。
- `src/tasks/event_vlm/evaluation/` の README とランナー（連続バッチ、逐次保存と再開、候補ごとの seed）
- `src/tasks/event_vlm/sft/README.md`（`prepare_chat`、`ModelAdapter`）
- `.agents/skills/tennis-meiji-ia/`（SKILL.md と references）
  - gpu キューは `JL/H=1` なので、`-n 1` で投入する。
  - login shell は csh なので、`ssh meiji-ia 'bash -s' <<'EOF2'` の形で実行する。

## branch と PR

- PR の base は #3388 の branch にする（`Closes #3474`）。
- #3388 の worker は、同じ branch で測定を続けている。
  - 向こうに新しい commit が入ったら取り込む。積んだ境界の commit を記録する。
  - #3388 の担当のファイルを大きく変える必要が出たら、変えずに `needs_parent` で返す。

## 進め方

### 1. 実装（GPU を使わない）

**共通のモジュール**
- tool の定義と、評価用・学習用の chat の描画を、1 つの共通モジュールにする。
- このモジュールは、#3445（A1 の学習）がそのまま使う。関数の入口を README に書く。

**描画のテスト**
- 評価用と学習用で、プロンプト部分の token が一致することを、M2・M3・M4 の固定 revision の tokenizer と chat template で示す。重みは使わない。
- 学習用の正解（assistant の tool call と、ターンの終端）を parser に通すと、元の引数に戻ることをテストで示す。
- `kind`・`subtype` が null のときの往復を、特に確かめる。XML の形式で、文字列の `"null"` にならないこと。
- M4 の非思考では、空の思考ブロックの扱いを、評価用と学習用でそろえる。

**生成の経路**
- M2〜M4 は vLLM 0.34.0 で、`qwen3_coder` parser を使う。
  - 名前指定の `tool_choice`、`strict: true`、`parallel_tool_calls: false` にする。
  - API サーバーを使うか、オフラインで同等の structural tag を使うかは、強制の効き方と速度を比べて決める。
  - 自由生成の対照と tool call は、同じ経路で比べられるようにする。経路が #3388 の自由生成と違う場合は、自由生成の対照もこの経路で回す。
- M1 は transformers。#3474 の本文の方針に従う。
- 思考モードは `reasoning_parser=qwen3` で、`<[local path]>` の後だけを制約する。

**守ること**
- 連続バッチ、入力の先読み、逐次保存と再開、候補ごとの seed は保つ。人間の判断で、評価は常に速く終わる構成にする。
- 静かなフォールバックを入れない。強制が効かない、parser が失敗する、などは記録してエラーにする。
- pytest、pre-commit、push 前の規約テストを通す。
- draft PR を作り、push する。

### 2. GPU の段階に入れる状態になったら、`needs_parent` で返す

- #3388 の GPU の測定が続いているので、親が順番を決める。
- 返すときに書くもの:
  - 条件ごとのジョブの構成
  - 見込みの時間
  - 確認済みの事項と未確認の事項

### 3. 64 件の検証（親が再開したら）

- #3474 の本文の条件と指標で行う。
- 順番:
  1. M4 の非思考の tool call を数件で確かめる（強制が効いているか、生出力が正しいか）。
  2. 非思考の残りの条件を回す。
  3. M1〜M3 を回す。
  4. 最後に、M4 の思考の tool call を回す。
- 思考の設定は、#3388 の最適化した思考の 64 件と同じにする（effort `xhigh`、上限、seed、サンプリング）。

## 停止条件

次のどれかに当たったら、観測した結果を添えて `needs_parent` で返す。
- VPN が切れて、SSH できない
- 強制がどの経路でも効かない
- M1 で、tool の定義を描画する標準の形が見つからない
- #3388 のファイルを大きく変えたくなった
- 上の分岐にない失敗

## 守ること（運用）

- 認証情報を、コマンド・ログ・記録に出さない。
- parent-sessions の運用記録（`worker-logs/*[local path]` など）は表示しない。
- 公開する記録では、ホストを `meiji-ia`、個人のパスを `$USER` と書く。
- WSL にはモデルの重みを置かない。
- test のデータはサーバーに送らない。
- 他の利用者の LSF ジョブに触れない。
- 長い待ちは local job で行い、SSH が切れても監視が終わらないようにする。

## 返すもの（最後）

- ready PR にして `done` で返す。
- 最終メッセージに書くもの:
  - HEAD
  - モデルごとの経路と、実際の設定（`SamplingParams`、構造化出力、parser）
  - 64 件の比較表（由来別と全体）
  - `parse_error` の内訳
  - 速度
  - 生出力と指標の SHA-256
  - 未実施の条件とその理由
  - 費用（GPU 時間、セッションの token）
