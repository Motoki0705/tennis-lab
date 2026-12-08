CUDA 13で固定幅整数型が未定義になるビルドエラーを修正しました。`rasterizer_impl.h` に `<cstdint>` を追加し、[WeatherEdit fork](https://github.com/Motoki0705/WeatherEdit/commit/3fc81fb78de7528894e6fc508cdd8506afbcbf5e) の固定commit `3fc81fb78de7528894e6fc508cdd8506afbcbf5e` をpush済みです。

tennis-lab側のローカルHEAD `757f9e603a40a445fc58c2aac3400744db3d5f36` に新しい固定commitを記録しました。CPUテスト29件（7.79秒）とpre-commitが成功し、経緯を[ドラフトPR #3194](https://github.com/Motoki0705/tennis-lab/pull/3194) に追記しました。

wheelの再ビルドとpush前の規約テストは、共有CPU・メモリの割当待ちです。sm_120の検証後にGPU smokeへ進みます。GPU消費は **0時間** です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T013346Z_298b9137d27f_i2710-w1-wheel-cstdint","20261202T013503Z_a4fa11996408_i2710-w1-cstdint-prepush"]}}