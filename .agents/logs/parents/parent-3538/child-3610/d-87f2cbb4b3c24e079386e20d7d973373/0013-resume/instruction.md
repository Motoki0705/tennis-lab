# 正式レビュー（round 2、major 2件）への対応

PR #3632（固定HEAD bfa8052e）への指摘。前回の3件の修正は確認済み。原文:

### 1. 重複クリップで打点サイドが食い違っても条件付き集計に入る

実行検証です。同じ保存試行にひも付く2クリップで、完全なS4打点窓がそれぞれデュースとアドを示す入力を `aggregate_statistics` に渡しました。0–0で `observe_serves` は理由なしの `deuce` を返し、デュース・得点の平均球速は90 km/h、分母1になりました。`_serve` が代表の `shot.geometry` だけをスコアと照合するため、別クリップの反対判定が捨てられます。統合した観測間の食い違いを理由付きで保留し、APIと集計の両方に反映してください。 [サイド判定](https://github.com/Motoki0705/tennis-lab/blob/bfa8052ef29925e0d74208d40dd231c3f4cb8162/src/tennis_scene/analytics/serve_analysis.py#L318-L345)

### 2. レットとフォルトが競合する試行を条件付き指標の母数に含める

実行検証です。既存の `merge_serve_views` で同一試行のフォルトとレットを統合し、`aggregate_statistics` に渡しました。サーブ行は結果を `overlapping_serve_evidence_conflict` で保留しましたが、平均球速は90 km/h、分母1になりました。集計の保留にはGTとの結果衝突だけが渡され、S3が保持したレットとの衝突は伝わりません。レットの可能性が明示されたこの試行を母数の保留に回し、既存の集計テストで保留理由と分母を確認してください。 [試行の保留](https://github.com/Motoki0705/tennis-lab/blob/bfa8052ef29925e0d74208d40dd231c3f4cb8162/src/tennis_scene/analytics/serve_analysis.py#L331-L346) · [母数判定](https://github.com/Motoki0705/tennis-lab/blob/bfa8052ef29925e0d74208d40dd231c3f4cb8162/src/tennis_scene/analytics/statistics.py#L939-L955)

## 親の判断

2件とも対応する。

1. 同じ保存試行に統合した複数の観測（重複クリップ）で打点サイドが食い違えば、代表の観測だけで決めず、理由付きで保留する。APIのサーブ行と集計の両方に同じ判定を使う。食い違う2クリップの入力で、サイドが保留され条件付き指標の母数に入らないことを単体テストで確かめる。
2. S3が保持したレットとの衝突（`overlapping_serve_evidence_conflict` など、サーブ行で結果を保留した理由）を、集計の母数の判定にも渡す。サーブ行で結果を保留した試行は、集計でも母数の保留に回す（行と集計で保留の判定を1か所にする）。既存の集計テストで保留理由と分母を確かめる。

同じ型（行と集計で保留・除外の判定が別々の経路にある箇所）がほかに残っていないかも確かめ、あれば同じく1か所にする。
V6の照合（94試行・91軌道・保留3件、サーブ指標48セル）をやり直し、件数が変わればその理由を書く。
修正後は関連の単体・契約・PostgreSQL結合テストとprepushを通し、同じPRへpushする。最後の返答にHEADと検証結果を短く書く。
