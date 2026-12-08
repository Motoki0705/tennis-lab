分析DBとWebの注釈名を、採否や出典が伝わる名前に改めました。既存DB向けの移行 `0017_annotation_names` を追加し、readyのPRを作成しました。 [PR #3965](https://github.com/Motoki0705/tennis-lab/pull/3965)

- `match_001` から再構築し、改名と再構築時のタイムスタンプ・指紋を読み替えて、全40表の行数、29表の行ID、統計3,412セル、Web API 162応答が一致しました。
- 空DBからの移行は成功し、列名・制約・インデックスと `match_001` の36,606ファイルで、改名対象の旧名は0件でした。 [分類表と照合結果](https://github.com/Motoki0705/tennis-lab/issues/3944#issuecomment-7508140704)
- pytest 1,143件、フロントエンド183件、サイト資産3件、pre-commitが通りました。PRのHEADでpush前規約テスト370件が315.92秒で合格しました。

親判断は、既存DBの移行履歴を整理するかと、日本語ラベルを追加するかの2点です。Web文言テスト1件は、軌道の欠測理由4件のラベル不足で、対照と候補の両方で失敗しました。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":3965,"head":"31e3c5b7b3b1f7d8867e9e4a1eed89590787072d","verification":[{"status":"passed","summary":"実試合の全40表の行数、29表の行ID、統計3,412セルとWeb API 162応答が一致"},{"status":"passed","summary":"空DBからの移行に成功し、列名・制約・インデックスとmatch_001の36,606ファイルで対象名0件"},{"status":"passed","summary":"pytest 1,143件、フロントエンド183件、サイト資産3件、pre-commitに合格。PRのHEADでpush前規約テスト370件に合格"},{"status":"failed","summary":"対照と候補のWeb文言テスト1件で軌道の欠測理由4件の日本語ラベル不足を再現"}]}