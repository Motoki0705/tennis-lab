PR #3153 の正式レビュー（round 1、run `parent-2750-509e7a5a329a4a579ea5dab99e8fe65a`）でmajorが1件出ました。親はこの指摘を採用します。同じbranch・worktreeで修正してください。

## 指摘（原文の要約）

**CPT文書とSFT回答にモデルの制御tokenが混入する。** 固定revisionの公式tokenizerで、M1とM3のターン開始 `<|im_start|>`（248045・124899）、M2とM4の `<think>`・`<tool_call>`（248068・248058）が専用IDに変換されるが、`all_special_ids` に含まれない。そのため `encode_document` の拒否判定（processors.py L271付近）を通り、#3151 のCPTコーパスに制御tokenが残る。M2とM4では公式processorに4フレームのRGBを渡すと、回答JSON内の両タグがテンプレートとoffsetの境界検査（processors.py L151付近）を通って教師範囲に入る。#3144 のSFTで、非thinkingの回答本文として制御tokenを学習することになる。

## 修正の要件

1. CPT文書とSFTの回答本文（呼び出し側が渡すテキスト）の両方で、モデルの制御tokenに当たるIDを拒否する。`all_special_ids` だけに頼らず、各固定revisionのtokenizerが持つadded token（`added_tokens_decoder` など）と、chat templateが使う制御文字列を根拠に、拒否対象の集合を明示的に作る。通常の語彙として扱うべきadded tokenがあれば、除外理由をコードかREADMEに書く。
2. コードが自分で付けるEOSやテンプレート由来のtokenは、従来どおり正しい位置にだけ現れること。
3. 拒否は例外で止める。置換・削除して続行しない（静かなフォールバックの禁止）。
4. テスト: 4モデルの実tokenizerで、指摘されたID（248045・124899・248068・248058）を含む文書・回答が両経路で拒否されることを検証する。単体テストでも拒否集合の構成を検証する。実資産がない環境でのskip条件は従来どおり明示する。
5. 同種の見落としがないか、4モデルのadded token一覧を確認し、拒否集合に入れたもの・入れなかったものを記録PR #3155 の仕様表かREADMEに一行で残す（二重管理しない）。

## 引き渡し

pre-commit、関連pytest（実tokenizerの結合テストを含む）、共通指示の規約テストを通してpushする。記録PR #3155 にも影響があれば同様に更新する。修正commitの完全HEAD、追加・変更したテストと結果、拒否集合の内訳を報告し、PR CI完了前に `state: "done"` を返す。
