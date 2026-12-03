規約テストが検出した設定境界の未登録を修正しました。CLI の9パスを共通の型付き境界で検証し、設定台帳との一致を確認しました。v6 の身体段階キャッシュキーに使うソースにも差分がないことを照合しました。

HEAD `6946b618dd541cf940fef669bebeb6f0b979d8a1` で、関連pytestは新規16件を含む62件が通過し、pre-commitも通過しました。このHEADの規約テストと、v6 validation 11 clip の参照生成・CPU再生・基準との再照合を起動しました。両方の結果を確認してから push と ready PR 作成へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T011349Z_30509174995c_i3307-prepush","20261203T011354Z_6dc2bc839798_i3307-final-v6"]}}