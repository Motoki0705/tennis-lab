# 外部知識から仮説を得る

- 開始時は、対象に近い論文・OSS・既存手法から、最初に試すべき候補を探す。
- 停滞時は、改善が止まる、類似仮説が続く、失敗の原因が不明といった兆候から、独立した視点を入れる時機をリードが判断する。
- 成果確定時は、必要に応じて先行研究との差、新規性、評価の妥当性を確かめる。

調査の頻度と量は次の実験の判断に必要な範囲で決める。リードの実験は進められる範囲で続ける。
検索や資料選定には [文献調査](literature.md) を使う。

## Briefを組む

リードが [読書ライブラリを先に引く](literature.md#読書ライブラリを先に引く)。該当する論文の ID・題名・一次資料 URL を brief に添え、
外部知識ワーカーが候補の同一性を確認してから新たな資料を調べられるようにする。

目的・研究issueの固定条件・[観測節の抜粋](records.md#観測の抜き出し)・必要な失敗事例を渡す。
開始時に観測がなければその旨を書く。成果確定時は比較値と測定条件を含める。
リードの解釈、採否、仮説一覧、研究記録の全文やそれらを読めるcheckoutへの参照は brief から除く。

候補ごとに、根拠となる論文またはOSSの出典、適用できる条件、具体的な変更と評価、期待される効果、
既存の失敗と何が異なるかを求める。出典で確認できる事実と、今回の条件への推論を区別してもらう。

## 読み取り専用で起動する

repo のルートで一時領域を用意し、UTF-8 の `$research_scout/brief.md` を作る。

```bash
research_scout=$(mktemp -d)
mkdir "$research_scout/input"
```

共通ランナーの `research_knowledge` プロファイルは Claude Code 2.1.333 以降を使い、
`Read`、`Grep`、`Glob` の作業ディレクトリを起動時の `input/` に固定する。
このプロファイルでは設定の読み取り許可で研究checkoutを開けず、`--read-dir` も指定できない。
出典の本文を調べさせる場合は、既存の [文献検索helper](literature.md#検索helper) などで取得した
公開論文・OSSの資料を `input/` に置く。検索結果や公開資料はリードの解釈を加えずに渡す。
資料を読む指示とファイル名を brief に添える。

<!-- example:opus -->
```bash
.agents/ops/lib/agent_exec.sh --agent claude --mode read-only --profile research_knowledge \
  --cwd "$research_scout/input" --prompt-file "$research_scout/brief.md" \
  --run-dir "$research_scout/run"
```

モデルとeffortは [agents.conf](../../../ops/lib/agents.conf) の `research_knowledge` の固定値を使う。
`run/result.json` の終了状態・選択モデルとeffort・観測された実効値を確認し、提案は `run/final.md` で読む。
実効値の観測範囲と欠測理由は [共通ランナーの契約](../../../ops/lib/README.md) に従う。
調査できなかった範囲は記録し、利用可能な資料と実験結果で続けられる作業を進める。

## 候補を取り込む

リードが一次資料の該当箇所と失敗事例を照合し、適用できる候補を出典付きの未検証仮説として `hypotheses.md` に入れる。
外部知識は候補の根拠として扱う。実験する順序と採否は、リードが固定条件と実測に照らして決める。
