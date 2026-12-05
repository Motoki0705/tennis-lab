#3590 の実装を push し、main 宛ての ready PR を作成しました。 [PR #3626](https://github.com/Motoki0705/tennis-lab/pull/3626)

- V6 では `metrics generate` と API が全 **2,136セル**で一致しました。新規の種類別・エリア別セルは490件です。
- 分析対象236打球のうち、打点エリアは144件で確定し、境界をまたいだ91件と座標欠測1件を保留しました。種類不明の91件とセンターボレー1件は5種類の集計母数から除外し、件数を別に返します。
- 入力の版を付けた軌道を **235件**保存し、全件を API で取得しました。専用 DB の構築前後で既存12コンテナの状態とマウントは一致しました。 [V6 照合結果](https://github.com/Motoki0705/tennis-lab/blob/7834ad1e9d13b726236fa666262d1e5b993e750e/outputs/shot-analysis/v6/verify.json)

Python 156件、フロントエンド13件、型検査、pre-commit、prepush 290件が通過しました。HEAD は `7834ad1e9d13b726236fa666262d1e5b993e750e` です。GitHub CI は起動済みで、完了確認は親のレビュー進行に引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}