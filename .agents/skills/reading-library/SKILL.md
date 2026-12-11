---
name: reading-library
description: 会話から論文の読書記録やメモを登録し、読書ライブラリで論文を探す。「これ読んだ」「読んだやつを記録して」「この論文の感想をメモしといて」「前に読んだあの論文どれだっけ」などの言い換えや音声入力でも使う。
---

# 読書ライブラリ

ユーザーが登録を頼んだときだけ書き込む。「これ読んだ」が登録の依頼かは会話から判断する。論文を話題にしただけのとき、以前の論文を尋ねられたとき、文献調査で候補を見つけたときは閲覧だけ行う。

## 以前の論文を探す

作業 checkout のルートから [検索 CLI](../../../knowledge/docs/reading-search.md) を使う。

```bash
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_search_reading.py --limit 5 -- "$QUERY"
```

覚えている手法・対象・比較を検索語にする。音声入力の誤変換がありそうなら、分かる範囲で言い換えや技術用語を試す。「先月」などは会話のタイムゾーンで日付の範囲に直し、読んだ日には `--read-from` / `--read-to`、登録した日には `--registered-from` / `--registered-to` を使う。「event_vlm の採録」は `--task event_vlm`、実際のコードとの関係は `--related code:src/tasks/event_vlm` で引く。

上位のカードと必要なメモ・関係を読み、思い出した手掛かりと照合する。題名、一次資料、該当する記述や時期を返す。読書状態が `unverified` のときは未確認と伝える。日付が不明な記録も探すなら、日付条件を外した結果と日付で確認できた結果を区別する。複数の論文が同じ手掛かりに合うときは候補を挙げる。

## 論文やメモを登録する

1. 読書ライブラリを先に検索し、一次資料・DOI・arXiv ID・OpenAlex ID・書誌を照合して論文を同定する。既存カードがあればその ID を使う。新規なら一次資料で題名・年・著者・識別子を確かめ、確認した内容から AI の要約を書く。題名の音声誤変換を含めて同定が曖昧なら、候補や不足している手掛かりをユーザーに返して同定してから登録する。
2. 新規論文は `add-paper --preferred-slug` に、手法・モデル・データセットの通称か題名の要点 2〜4 語を小文字英数字とハイフンで指定する。短名は 30 文字以内にする。登録 CLI が `paper-YYYY-` を付け、最新の main に同年の別論文が同じ短名で登録済みなら、30 文字以内に収まるように連番を付ける。
3. 読んだとユーザーが伝えたら `record-reading --status read --author user` を加える。読んだ日・読み方・発見経緯は、会話から分かる項目だけを渡す。メモは読みやすさ、誤字、段落、言い回しを整えて `add-note --author user --edited-by-ai` で保存する。ユーザーの主張・判断・確信度や留保は保つ。AI 独自の考察を添えるときは `--author ai` のメモにする。
4. 会話に裏付けがある使用箇所や論文同士のつながりは、根拠を添えて `add-relation --author ai` で記録する。公開されるカード・メモ・関係・根拠から、個人情報、秘密、署名付き URL、ローカルの絶対パスや個人環境のパスを除く。コードは公開 repo 相対パスで示す。省略によってメモの主張が変わるときは公開できる書き方をユーザーに確認する。
5. 依頼の全操作を一つの JSON 配列にし、`kg_publish_reading.py --batch` を一度呼ぶ。新規 ID の受け渡しには `id_from` / `endpoint_from` を使う。操作列と失敗時の `--retry` は [自動反映の契約](../knowledge-control/references/reading-publication.md) に従う。

   ```bash
   .venv/bin/python .agents/skills/knowledge-control/scripts/kg_publish_reading.py --batch "$REQUEST_JSON"
   ```

`merge_status: merged` を確認したら、記録の内容・論文 ID・PR を返す。`unchanged` は既存内容で依頼を満たしていることを伝える。失敗や `unconfirmed` では GitHub への反映を断定せず、返された段階と理由を伝え、再送は同じリクエスト記録を使う。
