# #3146 入力の差し替え（親の指示）

PR #3234（#3145）の正式レビュー round 1 で、収集版の監査と必須セルの判定にmajor 4件が出て、作成ワーカーが修正した。訂正版 `expanded-3145-v2` ができたので、#3146 の入力を v1 から v2 に差し替える。

## 親が行ったこと

- 残り4バッチのlocal job `20261202T060021Z_9135d6582b89_tennis-corpus-curation-remaining` を、ローカル枠の空き待ちのうちに停止した（生成・検査は1回も実行されていない）。同じ理由でworkerの自動再開も止めた。

## 訂正版の内容

- #3234 の新HEAD: `70c5072cb5de9d75209e301fe6a95a4178117932`（修正commit `45aaa113028ee6bb112779ef623cb6203ab5c276`）。PR #3234 は再レビュー中。
- `data/tennis_domain_corpus/expanded-3145-v2`: 選定124章節・71,817 token、選定 SHA-256 `40126d482f3137d4096cc344f8f91a07adcec2224e175cbd583a93ecb681defe`、manifest SHA-256 `9329fc8fb3e8e620725bd8bd1888800dec9619fb403d9a98432aae4ad21a8718`。原文・抽出JSON・台帳はv1とバイト一致。差分は `data/tennis_domain_corpus/expanded-3145-v2/collection-review-delta.json`。
- 必須34セルは 充足21・版未確定5・不足8（訂正前 23／5／6）。硬式の `service_let`・`unknown`・`net_in` などが不足に変わった。LSUは大会限定として一般の件数から外れた。
- 選定から外した節: `tennis-canada-shot-playbook` の `section:10#panel-how-a-service-game-works-b27874-l2-title`（チェンジエンドの説明が同団体の規則解説と食い違う）。
- 範囲を狭めた資料: `jalali-tennis-occlusion-2019` は接触前のフォアハンド方向予測の補助資料に限定（`section:10#sec6`・`section:11#sec6`・`section:13#sec10` は硬式 `unknown` の根拠から除外）。高砂市協会 `section:1` はポスト接触の部分根拠、レッツ `#page=7` は一般のバウンドの補助資料。

## やること

1. 親がこのbranchに #3234 のHEAD `70c5072` をmergeした（merge commit `405b8a8de`、競合なし。domain_corpusの関連pytest 58件成功）。この境界commitをPR本文に記録する。branchはまだpushしていない。
2. 入力を `expanded-3145-v2` に切り替え、各層のmanifestに v2 の選定・manifestのSHA-256を記録する。v1を入力とする成果を v2 の版に混ぜない。
3. 試行で作った成果（22知識ID・教材45文など）を v2 と照合する。外した節に由来するもの、Jalaliらの実験条件（接触前のフォアハンド方向予測）を越えて一般化したもの、訂正後に「不足」「大会限定」「部分根拠」になったセルを一般の規則として述べたものは、採用から外して除外一覧に理由付きで残す。残りは再利用してよい（再生成は不要）。
4. 残りのバッチを v2 を入力に起動し直す。費用の上限（cache込み入力 60,000,000、cache除外入力 4,000,000、出力 800,000 token）は試行の消費分を含めた累計で数える。
5. 以降は前の指示（e1）どおりに進める: N版・M版の確定、原文由来と合成を分けた計測、`D_m`、coverage、保持率、費用、PRとknowledge記録、`done` で返す。
