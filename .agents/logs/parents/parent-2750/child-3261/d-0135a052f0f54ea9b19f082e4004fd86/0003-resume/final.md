親の採否を反映し、`89d86b95d7d5725cfa737d3b07a10d7eb0f7690c` にコミットしました。広い自然本文は、40万tokenまで量について親の確認なしに拡張でき、超える場合は歩留まり・監査費・層別の充足を実測して親が判断します。合成の20%固定を廃止し、#3151の固定対象を明記しました。[親の採否](https://github.com/Motoki0705/tennis-lab/issues/3261#issuecomment-7347858814)

Wikipedia日英の公式ダンプは、次の収集子Issueで #3143 の取得器による経路判定と候補量の計測を行うと記載しました。今回は未取得・未計数です。

関連pytestは83件成功（4.91秒）。pre-commitのRuff・mypyとオフライン再計数も通過しました。push前規約テストは実行中です。通過後に同じ [PR #3266](https://github.com/Motoki0705/tennis-lab/pull/3266) へpushし、本文の `Closes #3261` と実行証拠を更新します。

このターンの23:06 JST時点の実測は入力2,080,784 token（cache除外28,432）、出力10,633 tokenです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T140545Z_c5e59b1c9503_dapt-accepted-prepush"]}}