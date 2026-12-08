#3927 の実装と記録を公開しました。両PRはレビュー可能な状態で、取り込んだmain以降の更新との競合も0件です。 [実装PR #3936](https://github.com/Motoki0705/tennis-lab/pull/3936) [記録PR #3938](https://github.com/Motoki0705/tennis-lab/pull/3938)

試合ディレクトリから69本を準備し、分割47/11/11と独立採点6本を確認しました。最新公開版との照合では、全69本で5配列のSHA-256、選手枠ID、イベント教師、採点範囲が一致しました。#2600 の固定準備との差は、親判断に沿って入力の版更新として記録しました。 [全69本の照合結果](https://github.com/Motoki0705/tennis-lab/blob/e436044e60d31d793e0c78f7bb3ccdbcfc11b0e2/knowledge/runs/run-i3927-match-learning-inputs/evidence/latest-scene-arrays.json)

Event VLMの2本で候補・照合結果・予測ハッシュが一致し、固定SFT評価444行の除外を維持しました。SFT公開目録はバイト一致し、旧公開版・旧RAW配置の読込口は0件でした。影響範囲のpytest 300件、pre-commit、最終HEADのpush前規約テスト272件が合格しました。規約テストの所要は319.78秒でした。

マージ後は、続行指示を受けて統合HEADの試合入力と旧配置の参照有無を照合します。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3936,"head":"e571db6fce3d50a47fb42d995f9e6b0479c2a098","verification":[{"status":"passed","summary":"全69本の5配列のSHA-256とラベルが最新公開版と一致。分割47/11/11と独立採点6本を確認"},{"status":"passed","summary":"Event VLMの2本の候補・照合・予測ハッシュ、固定SFT評価444行の除外、公開目録のバイト一致を確認。旧公開版・旧RAW配置の読込口0件"},{"status":"passed","summary":"影響範囲pytest 300件、pre-commit、最終HEADの規約テスト272件に合格。規約テスト319.78秒"},{"status":"passed","summary":"記録PR #3938のe436044e60d31d793e0c78f7bb3ccdbcfc11b0e2で独立採点6本の再現、Knowledge 928ノードと再現参照765件の検査に合格"}]}