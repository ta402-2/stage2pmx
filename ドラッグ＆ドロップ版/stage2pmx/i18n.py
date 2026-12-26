# -*- coding: utf-8 -*-
"""
i18n.py  --  英語を既定にして、Blender の言語が日本語のときだけ日本語で出すための小さな仕組み

  - コードの中の利用者向けの文章は英語で書き、T("English text") で包む。
  - 日本語訳は i18n_ja.py の辞書 JA(英語 → 日本語)。T() は言語が "ja" のときだけ辞書を引く(無ければ英語のまま)。
  - 画面(プロパティ名・説明・ラベル・オペレーター名)は、同じ辞書を Blender の翻訳機構(bpy.app.translations)に
    登録して訳す(__init__.py の register)。文章の中に値を入れるときは T("... %s ...") % (値,) の形にする。
  - 言語の決め方: set_language("en" | "ja" | "auto")。"auto" は Blender の表示言語(bpy.app.translations.locale)が
    日本語なら "ja"。環境変数 S2P_LANG(en/ja)があればそれを優先する(テスト用)。
    別プロセス(cli.py / preview.py)は --factory-startup で動くので表示言語を持たない。起動側が --lang で渡す。
"""
import os

_lang = None      # 未決定。最初に使うときに detect() で決める(set_language で明示もできる)


def detect():
    """Blender の表示言語から "ja" / "en" を決める(環境変数 S2P_LANG があればそれを優先)。"""
    forced = os.environ.get("S2P_LANG", "").strip().lower()
    if forced in ("ja", "en"):
        return forced
    try:
        import bpy
        loc = bpy.app.translations.locale or ""
    except Exception:  # noqa: BLE001
        loc = ""
    return "ja" if loc.lower().startswith("ja") else "en"


def set_language(lang):
    """"en" / "ja" / "auto"。戻り値は決まった言語。"""
    global _lang
    lang = (lang or "auto").lower()
    if lang == "auto":
        lang = detect()
    _lang = "ja" if lang == "ja" else "en"
    return _lang


def language():
    if _lang is None:
        set_language("auto")
    return _lang


def _ja_module():
    """辞書のモジュール。パッケージとして読まれているときは相対 import、テストなどで単体で読まれたときは同じフォルダの i18n_ja を読む。"""
    try:
        from . import i18n_ja
    except ImportError:
        import i18n_ja
    return i18n_ja


def _ja():
    return _ja_module().JA


def T(msg):
    """利用者向けの文章。言語が日本語なら辞書で訳し、無ければ英語のまま返す。"""
    if language() == "ja":
        return _ja().get(msg, msg)
    return msg


def ui_translation_dict():
    """bpy.app.translations.register に渡す辞書 {"ja_JP": {(context, msgid): 訳}}。"""
    JA = _ja()
    UI_KEYS = _ja_module().UI_KEYS
    ja = {}
    for en in UI_KEYS:
        tr = JA.get(en)
        if not tr:
            continue
        ja[("*", en)] = tr
        ja[("Operator", en)] = tr
    return {"ja_JP": ja}
