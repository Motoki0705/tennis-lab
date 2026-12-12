5120 tok の RL readiness v2、全件 val 評価、RL 後の再実行手順を実装し、ready PR を作成しました。関連テスト194件、push 前の規約テスト275件、pre-commit が通過しています。meiji-ia 上の固定入力と epoch-03 統合重みも照合済みです。 [PR #4465](https://github.com/Motoki0705/tennis-lab/pull/4465)

**GPU 投入前に、評価のコンテキスト上限を決める必要があります。**

- **8,192 tok** を維持すると、v1 との差は出力上限の設定だけになります。固定 pilot 112問中36問で実効出力上限が5,120 tokを下回り、最小は2,597 tokです。
- **12,288 tok** に広げると、照合済みの pilot 全112問で5,120 tokの出力枠を確保できます。v2 と全件 val のコンテキスト設定も変更します。

全件 val と固定 pilot の LSF 評価、Drive 保存、1024 tok との比較の knowledge 登録は、この判断待ちです。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":4465,"head":"183577dba00975bd28c9ba510939a5f8883eb218","verification":[{"status":"passed","summary":"関連 unit・integration 194件、pre-commit の Ruff・mypy に合格"},{"status":"passed","summary":"対象HEADのpush前規約テスト275件に合格。独立jobの所要425.09秒"},{"status":"passed","summary":"meiji-iaでval 1,267問、pilot 112問、epoch-03統合重みのSHA-256を照合"},{"status":"not_run","summary":"評価コンテキスト上限の判断待ち。LSF評価、Drive保存、結果のknowledge登録は未実施"}]}