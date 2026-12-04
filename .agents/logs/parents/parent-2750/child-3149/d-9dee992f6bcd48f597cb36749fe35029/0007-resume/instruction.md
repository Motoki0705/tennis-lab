# #3149 round 2: 改修版の再検証（親の指示・レビュアー）

改修担当 `fixer` の改修版ができた。round 1 と同じ独立性で、準備済みの rubric v2（SHA-256 `745503ad…`、round 2 の前にコミット済みのもの）を使って再検証する。rubric は変えない。

## 対象

- **改修版:** `data/tennis_domain_corpus/curated-3149-r1`
  - 本文は fixer の worktree の `.private/`（`.claude/worktrees/parent-2750-issue-3149-fixer/data/tennis_domain_corpus/`）にある。読むのはよいが、書き換えない。
  - 改修の PR は #3298（HEAD `6e0dd14993519f8763f00af5637558986c36afc9`）。
  - 改修記録は `knowledge/runs/run-i3149-domain-corpus-fix/README.md`。
- **manifest の SHA-256:** 最初に照合する。一致しなければ止めて `needs_parent` で返す。
  - clean `7860426c2c53cfa412c2300bed4b0a55fe1604aaa6a1c5ea330385ed0df809cd`
  - knowledge `1861304529902d79f899649f9da3e7c73e35fa924507e9d90ce24502bda61179`
  - n `8b05f0c714805b2d8f6e18977df21a84d080e07df5b83128e41e2d8873d229f7`
  - m `facbf67444781254e8654139868e741de18e207cbf5363f6d248a52109d45a3e`
  - training `a0fc278d09e60727a9418d71923a0900046fabef0e4533ddcff1975a2a3e7c87`
  - release `2aba77a1c6a9a354eaafdfc5d1c507b008b47df4a1a1b8872320c23d917e1fc0`
- **改修担当の自己申告:**
  - N版 45行・6,910 token、知識ID 10。
  - M版 68行・10,835 token、合成は29親系列・76例（Qwen本文で36.225%）。
  - 必須セル（出典数）は N 14/34、M 19/34。
  - これは自己申告なので、所与としない。

## 設計の変更（PR #3266、main にマージ済み）

DESIGN.md が3層の受入に変わった。

- 学習行は v2 の `TrainingRow`（`admission_layer`・`audit_level`）で、manifest は `domain_corpus.training.v2`。
- 自然文は `verified_knowledge`[local path]`full_gate`。
- 合成は初回最大30親系列で、全件・全ゲートを確認する（`synthetic`[local path]`full_gate`）。
- 合成の20%固定は廃止した。
- 広い本文の層は #3149 の対象外で、#3275 の判断で保留になった。

レビュアーの branch を最新の main に載せ替え、計測CLIが v2 の manifest を読めるようにする。旧版は `TrainingRowV1` で読む。

## round 2 でやること

1. **固定48件の追跡:** 同じ出典箇所・主張を追う。削除で欠けたものも、欠落として反映する。
2. **改修後の新規24件:** round 1 と同じ層化で、新しい seed により抽出する。抽出は判定の前に固定する。
3. **合成の全数確認:** 29親系列・76例すべてについて、原子主張・必要条件の忠実性、ラベルの正例と対比、全ゲートを確認する。親系列ごとにまとめて判定してよい。
4. **独立二重監査:** round 1 と同じ判定役の条件（`corpus_curation` プロファイル）で行う。不一致はあなたが一次資料で決着する。
5. **差分と回帰:**
   - round 1 の重大欠陥10件（rubric v2 の再採点では9件）が解消したか。
   - 同じ種類の欠陥が新しい標本に残っていないか。
   - 改修で新たに生じた欠陥はないか。
   - 改修によって落ちたセル・条件・例外が、正当な除外だったか。
6. **指標表:** 旧版（rubric v2 の基準値）と改修版を、分子・分母付きで並べる。

## 終了判断のための報告

DESIGN の完了条件ごとに、満たしたか・未達かを書く。完了条件は次のとおり。

- 必須ゲートの違反ゼロ
- 重大欠陥の残件ゼロ
- 登録した必須セルの充足
- 最低1回の review → fix → re-review

必須セルの不足は、要件を緩めずに「不足」として件数と理由を書く。残る欠陥があれば、次の改修案を工程つきで出す。

## 費用

- 判定役の上限（round 2）: cache込み入力 25,000,000 token、cache除外入力 3,000,000 token、出力 700,000 token。並列は6まで。
- 起動前に見込みを残枠から確保する。上限に届く見込みなら新しい起動を止める。進んだ分と、未監査の件数・層を返す。
- ワーカー自身のセッションは必要な確認に絞り、使用量を判定役と分けて記録する。
- 長い処理は local job で起動して待ってよい。枠は最小にする。

## 返すもの

draft PR #3256 を更新する。pre-commit、関連pytest、push前規約テストを通す。最終メッセージに次を書き、`needs_parent` で返す。

- 照合した SHA-256
- 標本の seed と SHA-256
- ゲート別の一致件数
- 重大欠陥の一覧（解消、残存、新規）
- 指標表
- 合成の全数確認の結果
- 完了条件ごとの判定
- 次の改修案（あれば）
- 費用
