# 読書ライブラリの検索

checkout のルートで実行する。論文カードは最新の保存内容から読み、JSON を標準出力に返す。

```bash
SEARCH=.agents/skills/knowledge-control/scripts/kg_search_reading.py
.venv/bin/python "$SEARCH" --limit 5 -- '人の動きを重力方向を揃えた世界座標で復元する'
.venv/bin/python "$SEARCH" --read-from 2026-11-01 --read-to 2026-11-30 --author user
.venv/bin/python "$SEARCH" --registered-from 2026-12-12 --reading-status unverified --task event_vlm
.venv/bin/python "$SEARCH" --related issue:2520
.venv/bin/python "$SEARCH" --related code:src/tennis_scene/configs/pipeline.yaml
```

## 絞り込みと結果

| 引数 | 一致条件 |
|---|---|
| `--reading-status read\|unverified` | カードの末尾の読書記録が示す現在の状態 |
| `--read-from` / `--read-to` | 同じ読書記録の日付が `YYYY-MM-DD` の閉区間に入る。片側だけも指定できる。日付が分かる記録があるカードが対象 |
| `--registered-from` / `--registered-to` | カードのパスが checkout の `HEAD` の first-parent 履歴に最初に加わったコミットの日付（記録された時差での暦日、Git `%cs`）。読書ライブラリへの移行分は移行日、未コミットのカードは日付不明。片側だけも指定できる。履歴を取得できない環境や shallow clone ではエラーになる |
| `--author user\|ai` | メモ・確定した関係・採録理由・読了記録の書き手。論文カードの AI 要約や初期の未確認記録だけでは一致しない。検索語との照合では、その書き手のメモ・関係・採録理由と共通の書誌・要約を使う |
| `--task TASK` | そのタスクへの採録理由がある |
| `--related TYPE:TARGET` | 確定した関係の `code:PATH`、`node:ID`、`issue:NUMBER`、`pr:NUMBER`、`paper:ID`、`note:ID`。論文や紐付くメモの両端からたどる。`node` は対象ノード、`issue` は該当の `issue` を持つノードの `papers` からも逆引きする。`code` は `registry/deployments.yaml` で対象の `config` に記された `papers` からも逆引きする。コードはパスの完全一致またはディレクトリ配下。採録理由に出てくる番号は検索語でも探せる |
| `--limit N` | 既定は 20 件。`0` は全件。`total` はこの上限を適用する前の一致件数 |

フィルタ同士と複数の `--related` はすべて満たす論文を返す。検索語を省略したときは、最新の既知の読書日が新しい順、読書日不明は最後、同日は論文 ID 順。検索語つきのときは、書誌の完全一致、関連度の降順、論文 ID 順で並ぶ。

成功は終了値 0 と `{"ok":true,"total":N,"results":[...]}`。各結果は `id`、`title`、`year`、一次資料の `source`、`external_ids`、最新の `summary`、knowledge root 相対の `path`、`reading_status`、最新の既知の `read_date`（不明は `null`）、`exact_match`、`score`、検索語が一致した `matched_fields` を持つ。登録日を絞ったときは `registered_date` も含む。引数・読み込みのエラーは終了値 2 と `{"ok":false,"error":"理由"}`。

## 検索方式と Web UI の共用

日本語の短い句が英語の題名より日本語要約に現れるため、題名・著者名・要約・カードの補足本文・メモ・確定した関係の根拠と相手先・採録理由・識別子を使った全文検索を選んだ。Unicode の文字幅・大小文字・かな表記を正規化し、日本語の文字 2〜3 グラム、その他の単語と文字 3 グラム、少数の技術用語の表記・同義語を照合する。文書頻度で語の重みを調整し、一つの語に対して最も重い一致箇所を使う。文書と検索語のどちらでも、同じ語の繰り返しは加点しない。

検索語の各文字には、その文字を含む一致のうち最も重いものだけを数える。検索語に同じ語が繰り返し現れるときは、最初の出現だけを数える。n-gram の重みは長さで割って各文字に配るため、一つの語から重なって作られる n-gram や表記の系列を重ねて加点しない。各フィールドの一致は、そのフィールドの索引語の数が論文間の平均より多いほど、BM25 の長さ正規化（標準値の k1=1.2、b=0.75）で弱める。メモや関係が長い論文が偶然の部分一致で上位を占めないようにし、論文が増えても順位を保つ。改善前後の[順位の比較](../../scripts/ci_metrics/4762/reading-search-ranks.tsv)は、検索器を見ずに書いた[追加の評価質問](../../scripts/ci_metrics/4762/reading-search-heldout.json)を含め、[評価スクリプト](../../scripts/ci_metrics/4762/reading_search_eval.py)で再現できる。語の重なりが乏しい言い換えは、別の手掛かりや日付・関係を使う。

検索ごとに Markdown を読み、索引はその実行のメモリに作る。検索語、メモ、論文データを外部サービスへ送信する処理はなく、検索時の外部費用はない。新規論文の書誌の確認や公開は別の操作として [登録の手順](../../.agents/skills/reading-library/SKILL.md#論文やメモを登録する) を使う。

Next.js は Node.js サーバーから `execFile` で同じ Python CLI を呼ぶ。checkout ルートの `.venv/bin/python` とスクリプトの絶対パス、引数配列を使い、ユーザーの検索語は `--` の後に一つの引数として渡す。CLI と UI の `KNOWLEDGE_DIR` は同じルートを使う。ページ分けを UI で行う場合は `--limit 0` を渡し、`results` の順序を使う。終了値 2 はエラーとして扱う。質問と正解 ID は [共通の固定質問セット](../../tests/fixtures/knowledge/reading-search-queries.json) を使用する。
