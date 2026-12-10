実データ3クリップは、共有コート、人物観測、追跡、身体を含む元シーンの生成まで完了しました。共有コートは全12組が使用可能でした。最初のボール2D登録でフレーム列の型検証に失敗し、終了値は1、Codexの呼び出しは0回でした。経過は [PR #3989](https://github.com/Motoki0705/tennis-lab/pull/3989) に記録しました。

修正版 `a9ebc43b9a6f85d40c18983cac1a9c6b69864847` でフレーム列をタプルとして渡すよう変更しました。カメラ順、媒体ハッシュ、フレーム番号、PTSを照合する回帰テスト2件とpre-commitが通りました。

完成済み成果物のチェックサムと、実データ3クリップのボール2D登録をワーカー起動直前まで確認するCPUジョブを登録しました。push前検証と両方の結果を受けて、全工程の再実行に進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T011308Z_eab4ff81cc04_i3786-ball-frames-prepush","20261209T011308Z_4061f5c98b04_i3786-ball-registration"]},"pr":3989,"head":"906d7cd1b83a6313aeee9d83005fb5b1a23a8f96","verification":[{"status":"passed","summary":"現PR HEADで実データ3クリップの共有コート、人物観測、追跡、身体を含む元シーンの生成まで完了。共有コートは全12組が使用可能"},{"status":"failed","summary":"最初のball_2dでVideoAnnotationInput.framesの型検証に失敗し終了値1。Codex呼び出しは0回"},{"status":"passed","summary":"ローカル修正版a9ebc43b9の回帰テスト2件とpre-commitに合格。失敗した実行の記録を追加し、knowledge検証でエラー・警告0件"},{"status":"not_run","summary":"修正版の全工程、Codex注釈、目録・形式・品質の比較は実データ登録とpush前検証の結果待ち"}]}