固定7本・5,376フレームの CPU 再生を再投入しました。前回の停止原因は、現行の TensorRT API が追加した `require_environment` 引数に C1 の再生用コードが対応していなかったことです。再生用コードを修正し、保存済みエンジンのハッシュ・宣言・バッチプロファイルの照合には現行 API を使います。

解析ヤコビアンの実装は、関連試験59件と pre-commit が通った版です。全件の同値性、S1 配置・scene の座標差、三角測量の CPU 時間と wall を確認してから PR 作成を判断します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T001220Z_8bcd834f3e21_i3302-jacobian-replay-v3"]}}