正式レビューの major 2件を修正し、ready の [PR #3527](https://github.com/Motoki0705/tennis-lab/pull/3527) に push しました。PR 本文に回帰テスト、再実行の証拠、旧 C21 との69点分の差を記載しました。

- `bb9df4694b0cf3032bc9cc474ba162f2e6a9cd57` で、最終 test の事前登録に `sequence_rules` を固定しました。規則の不一致と旧形式は参照データの読み込み前に拒否します。
- `02ec869aa99317a907ec2fe41b25f5a0f8cb504a` で、DP が使った接触をイベント ID で保存し、表示フレームを元のイベントから取得するようにしました。C21 のサーブ参照漏れは32件から0件になりました。

最終 HEAD `02ec869aa99317a907ec2fe41b25f5a0f8cb504a` で、E012 の train・val・test は各28条件の採点が保存版と SHA-256 で一致しました。レビュー修正前後で C21 の全1,646統計セルと69点の結果も一致しました。

変更範囲184件、固定記録の関連43件、push 前の規約テスト291件、pre-commit が通過しました。C23 は固定 C21 ハッシュとの既知の不一致を再現し、`legacy` の投影は E012 取り込み前の実測と一致しました。[PR CI は実行中です](https://github.com/Motoki0705/tennis-lab/actions/runs/47491484049)。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}