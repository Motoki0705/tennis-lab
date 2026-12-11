## 親からの補足

- 使える部品（main にマージ済み）:
  - 保存形式と登録CLI: `knowledge/reading_library/`、`.agents/skills/knowledge-control/scripts/kg_reading.py`、仕様は `knowledge/docs/papers-and-citations.md#読書ライブラリの保存形式`（#4382）。
  - 自動反映の入口: `.agents/skills/knowledge-control/scripts/kg_publish_reading.py`（`--batch` で1回の依頼の複数操作を1PRで反映）、運用契約は `.agents/skills/knowledge-control/references/reading-publication.md`（#4383）。skill の登録手順はこの入口を使い、1回の依頼は1回の `--batch` にまとめる。
  - 実データ: 旧 Papers から移行した41本と、#3914 で採用にした81本（#4384）。ほとんどが読書状態「未確認」で、要約は日本語、題名は英語。検索の固定の質問セットはこの実データから作る。
- ユーザーは音声入力で話すことが多い（誤変換を含む）。「これ読んだ」「メモして」「前に読んだ○○の論文」などの言い方は揺れるので、skill の description は言い換えでも発火するように書く。メモは AI が整えて保存してよい（2026-12-12 の合意。言い回しは変わってよいが、主張・判断は変えない）。整えたメモは `author: user`・`edited_by_ai: true`。
- 書き込むのはユーザーが頼んだときだけ。会話で論文を扱っただけでは登録しない。
- 検索方式は、#4386 の Web UI が CLI と同じ結果を返す必要がある（#4386 の受入条件）。Web UI（Next.js）から使える形（共有の索引ファイル、同じアルゴリズムのTS実装、サーバーからのCLI呼び出しなど）を前提に選び、理由を文書に残す。外部APIを使う場合は送る内容と費用、APIが使えないときの挙動（静かに別方式へ落とさない）を書く。GPUは使わない。
- 公開repoへの実際の登録（main への反映）は行わない。登録手順の通し確認は一時repoか fake gh で行う。実データでの最初の登録は、ユーザーが実際に頼んだときに親が確認する。
- 新しい skill は `.agents/skills/` 配下に置き、`.claude/skills` から見えることを確認する（`.claude/skills` は `.agents/skills` への symlink）。
