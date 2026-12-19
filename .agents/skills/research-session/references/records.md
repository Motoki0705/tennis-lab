# 研究記録

| 読み手 | いつ読むか | 何に使うか | 読む形 |
|---|---|---|---|
| 親AI本人 | 毎ループ | 次の仮説を選ぶ、同じ失敗を繰り返さない | `state.md`・`ledger.md`・未決の仮説だけ。全実験の詳細は必要なときだけ開く（コンテキストを肥大させない） |
| 後任の親AI | 中断・交代のあと | 研究を再開する | `state.md`（実行中のworker/job、次の一手、予算の消費）と研究issue本文の固定条件 |
| 実験ワーカー | 委任されたとき | 実装・評価 | 固定条件、今回の仮説と変更、関係する失敗だけを親が具体指示に書く |
| 外部知識ワーカー | 開始時・停滞時・成果確定時 | 新しい仮説の提案 | 固定条件と、実験記録の「観測」節と失敗事例だけ。親の「解釈」節と `hypotheses.md` の親の見立ては渡さない |
| 人間 | 成果が出たとき・終了時（途中はdraft PRで任意に閲覧） | 採否の把握、停止 | 研究issueコメントの要約と最終報告 |
| 将来の研究 | 別のセッション | 既に試したことを調べる | 昇格したknowledgeのrun/groupノード、`summary.md`、終了時の `report.md`。研究のまとめのgroupノードから最終報告へリンクする |

## 保存先とひな形

研究ごとに一意のslugを決め、`knowledge/research/<slug>/` に次のひな形をコピーする。
このディレクトリにはMarkdown（`.md`）だけを置き、昇格する図や指標ファイルはrunノードの保管先へ置く。
実験と仮説は研究内で `E001`、`H001` から採番し、同じIDでファイル・表・仮説・実験を結ぶ。
並行で実験するときも親が発行し、記録branchを更新する。

| ファイル | 書く内容・更新する時機 |
|---|---|
| [`state.md`](../templates/state.md) | 現在のbest、実行中の実験・worker名・job ID、次の一手、合意した上限と予算消費、研究IssueとPR（旧方式では研究ループの子も含む）。現在地が変わるたびに上書きし、最終testの事前登録をcommitで残す |
| [`ledger.md`](../templates/ledger.md) | 実験ID、仮説ID、変更、主指標、判定を1実験1行。失敗や中断も実験を回収するたびに1行追記。詳細は実験記録にリンク |
| [`hypotheses.md`](../templates/hypotheses.md) | 仮説ID、未検証・検証中・支持・棄却の状態、判断理由、実験IDと出典。判定不能のときは根拠を残し、次の検証が必要な候補として扱う |
| [`experiments/E###.md`](../templates/experiment.md) | 仮説、変更、commit・config・データ版・評価コマンド、定量・定性の観測、親の解釈、判定、次の方向と費用。失敗理由と不足した証拠も残す |
| [`report.md`](../templates/report.md) | 研究終了時に必ず作成する最終報告。停止理由、到達点、採否、消費予算、残課題と根拠 |

GPU時間とtokenはtraining queueのjob結果や共通ランナーの `result.json` など、利用した出典と単位を添える。
GPU占有時間とqueue待ちを区別する。取得していない値は未取得と書き、取れた値だけを消費量として集計する。

採用するコードは正式PRへ載せる。不採用の実験は、基準commit、変更したファイル・関数・設定値、
要点となる短い差分などを記録し、その情報で組み直せるようにする。
実験コード全体は保存先に含めず、消す前に記録と必要な測定根拠を確保する。

## 観測の抜き出し

実験記録には `## 観測` と、それに続く `## 解釈` の見出しをこの表記で一度ずつ置く。
観測には実測・ログ・目視の事実を書く。原因の推定や採否の理由は解釈に書く。
観測内の小見出しを使うときは `###` 以下にし、ログ抜粋の行頭に `## ` がある場合はインデントする。
外部知識のbriefへ転記するときは、`experiment_record` に実験記録のパスを入れて次を使う。

<!-- example:observations -->
```bash
awk '
  inside && /^## / {
    if ($0 != "## 解釈") exit 1
    printf "%s", observations
    done = 1
    exit
  }
  /^## 観測$/ { inside = 1; next }
  inside { observations = observations $0 "\n" }
  END { if (!done) exit 1 }
' "$experiment_record"
```

## Draft PRを更新する

新規のリードは研究Issueを `Refs #番号` で参照する統合PRに実験記録を含める。途中経過はdraftに残し、実験ID・版・ジョブID・残予算を更新する。子の予約と記録専用の自動マージは使わない。[成果の公開](loop.md#採用成果のprを取り込む) に従う。

### 進行中の旧方式の記録PR

1. `main` と各実験の開始commitに共通する祖先から、`codex/` 配下の記録専用branchと
   [専用worktree](../../../ops/storage_tier/README.md#worktrees-and-service) を用意する。
   この起点で研究ループの子の `primary` に予約する。親が日々の記録を更新し、`primary` は終了時の記録PRを担当する。

   ```bash
   tl parent --parent "$research_issue" delegate --reserve-only --child "$loop_issue" \
     --worker primary --agent codex --branch "$record_branch" --worktree "$record_tree"
   ```

2. 記録worktreeで `origin/main` を取得し、`git merge --ff-only origin/main` で記録branchを進める。
   初版をcommitしてdraft PRを開き、本文で研究issueを参照し、`state.md` にPR番号を記録する。
   実験結果の回収、jobの開始・中断、交代のたびに再開に必要な記録を更新してpushする。
3. 採用成果は [実装PRに付随する記録PR](loop.md#採用成果のprを取り込む) として、
   研究終了時は [研究ループの子を閉じる記録PR](loop.md#終了と再開) として現在のdraftを確定する。
   実行証拠は [記録PRの作り方](../../../ops/review/README.md#記録専用prの実行証拠) に従う。
4. 付随する記録PRをマージしたら、記録worktreeのHEADがそのPRでマージしたHEADと一致し、
   作業ツリーがcleanであることを確認する。`origin/main` を取得し、同じbranchを
   `git merge --ff-only origin/main` で進める。次の記録更新をcommitして同じbranchをpushし、
   新しいdraft PRを開いて番号を `state.md` に記録する。終了時も予約済みのbranchとworktreeを使う。

## 確定した知見を昇格する

採用する成果と、条件を明示して棄却できた結果を
[knowledge-control](../../knowledge-control/SKILL.md#record-or-correct-evidence) に従ってrunノードにする。
基準値、評価条件、実験ID、根拠を記す。
明確な棄却は次の成果の公開時か、研究終了時に昇格する。公開の節目まではdraft PRで保全する。

終了理由にかかわらず、研究ディレクトリの `report.md` に最終報告を書く。
この研究で昇格したrunまたは関連付ける既存ノードが1件以上あれば、それらを `members` に指定したまとめのgroupノードを作り、本文から `report.md` へ相対リンクする。
対象が0件なら最終状態と `report.md` を残し、groupノードは作らない。
[終了と再開](loop.md#終了と再開) に従い、新規リードは統合PRに記録を含め、研究Issueの終了判断を人間に委ねる。進行中の旧方式の親だけが記録PRで研究ループの子を閉じる。

各ノードの `summary_impact` をタスクの現状判断と照合し、更新が必要なら同じPRで
[`summary.md`](../../../../knowledge/summary.md) を更新する。
手順と宣言の意味は [knowledge変更の完了手順](../../knowledge-control/SKILL.md#complete-a-knowledge-change) を参照する。
