[PR #4546](https://github.com/Motoki0705/tennis-lab/pull/4546) をreadyで作成しました。HEADは `a6f9c4829` です。

- push前の規約テスト373件が合格しました。所要348.42秒です。
- [PRの全体CI](https://github.com/Motoki0705/tennis-lab/actions/runs/48995986749) と [mainの全体CI](https://github.com/Motoki0705/tennis-lab/actions/runs/48995989658) を同じ条件で起動しました。

CI比較を独立ジョブに引き渡しました。再開後にmainとの差分を確認し、PR本文へ結果を記録します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T161330Z_2bb7980623f4_i4501-ci-compare"]},"pr":4546,"head":"a6f9c482921921bbc69572f9f61202531db26d33","verification":[{"status":"passed","summary":"依存補完後のprepushは373件合格、終了値0、348.42秒"},{"status":"passed","summary":"CPU回帰1570件合格、変更対象307件全件合格。Hydra合成4構成一致、CPU各1更新成功"},{"status":"passed","summary":"対象HEADをpushし、ready PR #4546を作成"},{"status":"not_run","summary":"PR CI 48995986749とmain CI 48995989658の失敗差分は独立jobで確認中"}]}