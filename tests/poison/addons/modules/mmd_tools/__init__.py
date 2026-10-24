# -*- coding: utf-8 -*-
# 「毒入り」MMD Tools。v0.2 は MMD Tools を一切使わないはずなので、これが import された時点で変換を失敗させる。
# run_tests_v2.sh が BLENDER_USER_SCRIPTS=tests/poison(= addons/modules が sys.path に入る)を付けて v0.2 の変換・UIテストを動かす(子プロセスにも引き継がれる)。
# ※ MMD Tools の読み込みが必要な「答え合わせ」側(check_pmx_v2.py / diff_vs_v01.py / v0.1 オラクル)には付けない。
raise ImportError("MMD Tools が import されました: stage2pmx v0.2 は MMD Tools に依存してはいけません(tests/poison/mmd_tools)")
