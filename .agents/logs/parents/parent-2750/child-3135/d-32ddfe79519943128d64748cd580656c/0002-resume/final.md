coverage-r2の全69本と46,228フレームの予測をSHA-256で検証しました。保存済みtest 11本はピークと確率が一致しました。

V4のoracle 620件と上流候補727件を照合し、TP 558件、誤分類2件、重複0件、時刻ずれ16件、その他FP 20件、FN 61件を記録しました。採点対象外131件のうち122件がV4除外注釈の近傍です。trainは検出器が学習に使った映像への推論であることも、[照合記録](https://github.com/Motoki0705/tennis-lab/blob/0ee9a5022c23c92e6b38ca9cb61ed0095ffc6ed2/knowledge/reports/meiji-v4-event-vlm-inputs.md)に明記しました。

HEAD `0ee9a5022c23c92e6b38ca9cb61ed0095ffc6ed2` で関連pytest 33件とpre-commitが通過しました。全件の窓生成・SHA-256照合とpush前の規約テストを登録済みです。両ジョブの結果を確認後、実測容量と生成manifestを添えてready PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T153442Z_78e68ee7cbc1_i3135-v4-windows","20261201T153446Z_6215716c604d_i3135-prepush"]}}