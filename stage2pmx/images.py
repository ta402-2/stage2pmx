# -*- coding: utf-8 -*-
"""
images.py
---------
画像（テクスチャ）まわりをまとめたモジュール。
- 元ファイルの場所の特定（見つからなければ .blend の周りを自動で探す）
- PMX の textures/ フォルダへの書き出し（ASCII の安全な名前。元の名前との対応を記録）
- パック画像・EXR/HDR/WebP/TGA/TIFF など MMD で扱いにくい形式は PNG にして書き出す
"""

import os
import re
import time

import bpy
import numpy as np

from .i18n import T
from .util import UniqueNames, ascii_stem, io_error_text

# そのままコピーして使える形式（拡張子 → 書き出す拡張子）
_COPY_EXTS = {".png": ".png", ".jpg": ".jpg", ".jpeg": ".jpg", ".bmp": ".bmp"}
# Blender の file_format → 書き出す拡張子（パック画像用）
_FORMAT_EXT = {"PNG": ".png", "JPEG": ".jpg", "BMP": ".bmp"}

_SKIP_DIRS = {"library", "node_modules", "__pycache__", "appdata", "applications", "system", "windows",
              "program files", "program files (x86)", "$recycle.bin"}

TEXTURE_DIR = "textures"


def png_info_bytes(h):
    """PNG の先頭の数十バイトから (ビット深度, カラータイプ, インターレース)。PNG でなければ None。"""
    if len(h) < 29 or h[:8] != b"\x89PNG\r\n\x1a\n" or h[12:16] != b"IHDR":
        return None
    return h[24], h[25], h[28]


def png_info(path):
    """PNG ファイルの (ビット深度, カラータイプ, インターレース) を、ファイルの先頭(IHDR)だけ読んで返す。PNG でなければ None。"""
    try:
        with open(path, "rb") as f:
            h = f.read(33)
    except OSError:
        return None
    return png_info_bytes(h)


def split_name(path):
    """Windows 形式（バックスラッシュ）のパスも含めてファイル名だけを取り出す。"""
    return re.split(r"[\\/]", str(path or ""))[-1]


class ImageResult:
    """1つの画像を書き出した結果。"""

    def __init__(self):
        self.rel = None            # PMX から見た相対パス（"/" 区切り。例: textures/foo.png）
        self.abs_path = None       # 書き出したファイルの絶対パス
        self.source = ""           # 元の場所（表示用）
        self.status = "ok"         # ok | missing | error | unsupported
        self.found_at = None       # 自動探索で見つけた場所
        self.converted = False     # PNG に変換した
        self.has_alpha = None
        self.size = None           # (w, h)
        self.message = ""
        self.io_error = False      # 出力先への書き込みに失敗した（画像のせいではない）


class ImageExporter:
    def __init__(self, out_dir, source_blend, notes, write=True, owned=None):
        self.out_dir = out_dir
        # 前回までの変換が textures/ に書いたファイル名(小文字)。ここに無い既存ファイルは利用者のものかもしれないので上書きしない
        self.owned = set(str(n).lower() for n in (owned or []))
        self.tex_dir = os.path.join(out_dir, TEXTURE_DIR)
        self.source_blend = source_blend
        self.notes = notes
        self.write = write
        self.names = UniqueNames()
        self._cache = {}
        self._index = None
        self._protected = None     # 元画像(の実ファイル)の場所の集合。ここに書き込んで元画像を壊さないための印
        self.last_reserve_renamed = False
        self.records = []          # [{"file","source","kind"}]（report.json の textures）

    # -- 基本 ------------------------------------------------------------

    @staticmethod
    def _key(path):
        try:
            return os.path.normcase(os.path.realpath(path))
        except OSError:
            return os.path.normcase(os.path.abspath(path))

    def _protected_set(self):
        """利用者の元画像の実ファイルの場所。ここへは絶対に書き込まない(出力先が元画像のフォルダの中でも壊さない)。"""
        if self._protected is None:
            prot = set()
            try:
                for img in bpy.data.images:
                    p = self.raw_path(img)
                    if p:
                        prot.add(self._key(p))
            except Exception:  # noqa: BLE001
                pass
            self._protected = prot
        return self._protected

    def protect(self, path):
        if path:
            self._protected_set().add(self._key(path))

    def reserve(self, stem, ext=".png", own_source=None):
        """新しいファイル名を確保して (相対パス, 絶対パス) を返す。
        候補の場所が元画像の実ファイルと同じなら、別の名前にする(own_source は「この書き出しの元ファイル」。
        同じ場所への単なるコピーは何もしなくてよいので、その場合だけ同じ名前を許す)。"""
        stem = ascii_stem(stem)
        prot = self._protected_set()
        own = self._key(own_source) if own_source else None
        self.last_reserve_renamed = False
        while True:
            fname = self.names.take(stem, ext)
            absp = os.path.join(self.tex_dir, fname)
            k = self._key(absp)
            if k == own:
                break
            foreign = os.path.exists(absp) and fname.lower() not in self.owned     # 出力先に元からある、前回の変換が書いたのではないファイル
            if k not in prot and not foreign:
                break
            self.last_reserve_renamed = True
        return "%s/%s" % (TEXTURE_DIR, fname), absp

    def _ensure_dir(self):
        if self.write:
            os.makedirs(self.tex_dir, exist_ok=True)

    # -- 探す --------------------------------------------------------------

    def _build_index(self):
        """.blend のフォルダ(下3階層)と親フォルダ(下1階層)のファイル名索引を作る。"""
        index = {}
        base = self.source_blend or bpy.data.filepath
        if not base:
            self._index = index
            return
        bdir = os.path.dirname(os.path.abspath(base))
        roots = [(bdir, 3), (os.path.dirname(bdir), 1)]
        seen_dirs = set()
        t0 = time.time()
        budget = 60000
        for root, max_depth in roots:
            if not root or not os.path.isdir(root):
                continue
            stack = [(root, 0)]
            while stack:
                d, depth = stack.pop(0)
                if d in seen_dirs:
                    continue
                seen_dirs.add(d)
                if budget <= 0 or time.time() - t0 > 8.0:
                    break
                try:
                    with os.scandir(d) as it:
                        entries = list(it)
                except OSError:
                    continue
                for e in entries:
                    budget -= 1
                    try:
                        if e.is_file():
                            index.setdefault(e.name.lower(), []).append(e.path)
                        elif e.is_dir() and depth < max_depth:
                            nm = e.name.lower()
                            if nm.startswith(".") or nm in _SKIP_DIRS:
                                continue
                            stack.append((e.path, depth + 1))
                    except OSError:
                        continue
        self._index = index

    def find_by_name(self, filename):
        if not filename:
            return None
        if self._index is None:
            self._build_index()
        hits = self._index.get(filename.lower())
        if not hits:
            return None
        for h in hits:  # 大文字小文字まで同じものを優先
            if os.path.basename(h) == filename:
                return h
        return hits[0]

    # -- 画像の元ファイル -----------------------------------------------------

    @staticmethod
    def raw_path(image):
        try:
            p = image.filepath_raw or image.filepath
            if not p:
                return ""
            return os.path.normpath(bpy.path.abspath(p, library=image.library))
        except Exception:  # noqa: BLE001
            return str(image.filepath or "")

    def locate(self, image):
        """画像の実ファイルを特定する。戻り値: (kind, path, found_by_search)
        kind: 'file' | 'packed' | 'generated' | 'missing' | 'unsupported'"""
        src = image.source
        if src in {"MOVIE", "SEQUENCE", "VIEWER", "TILED"}:
            return "unsupported", "", None
        if src == "GENERATED":
            return "generated", "", None
        if image.packed_file is not None:
            return "packed", "", None
        path = self.raw_path(image)
        if path and os.path.isfile(path):
            return "file", path, None
        # 見つからない -> 自動で探す
        cands = []
        if image.filepath:
            cands.append(split_name(image.filepath))
        cands.append(split_name(image.name))
        for name in cands:
            found = self.find_by_name(name)
            if found:
                self.protect(found)
                return "file", found, found
        return "missing", path, None

    # -- 書き出し ------------------------------------------------------------

    def export(self, image, use_alpha=True):
        """画像を textures/ に書き出す（write=False のときは予定だけ）。結果は ImageResult。
        use_alpha=False は「材質が画像のアルファを使っていない」。MMD は画像のアルファをそのまま透明にしてしまうので、
        アルファが実際に変化している画像は、アルファを取り除いた PNG で書き出す。"""
        key = (image.as_pointer(), bool(use_alpha))
        if key in self._cache:
            return self._cache[key]
        res = self._export(image, use_alpha)
        self._cache[key] = res
        return res

    def _export(self, image, use_alpha=True):
        res = ImageResult()
        res.source = image.filepath or image.name
        try:
            res.size = tuple(image.size)
        except Exception:  # noqa: BLE001
            res.size = None
        try:
            res.has_alpha = image.depth in (32, 64, 128)    # 画像ファイルがアルファチャンネルを持つか
        except Exception:  # noqa: BLE001
            res.has_alpha = None

        kind, path, found = self.locate(image)
        if kind == "unsupported":
            res.status = "unsupported"
            res.message = T('This kind of image (movie, sequence, UDIM, etc.) cannot be made into a single image')
            return res
        if kind == "missing":
            res.status = "missing"
            res.source = path or image.name
            return res
        if found:
            res.found_at = found
            self.notes.fixed(
                T("Image '%s' was not in its original location, so a file with the same name found in %s was used") % (image.name, found),
                T("Image '%s' is not in its original location, so a file with the same name will be searched for "
                  'in %s and used') % (image.name, found),
            )

        stem = os.path.splitext(split_name(path) if path else image.name)[0] or image.name

        def reserve(ext, own_source=None):
            rel, absp = self.reserve(stem, ext, own_source=own_source)
            if self.last_reserve_renamed:
                self.notes.fixed(
                    T("There is another file with the same name (such as the original image) where image '%s' is "
                      "written, so it was written under a different name, '%s' (that file was not changed)") % (image.name, os.path.basename(absp)),
                    T("There is another file with the same name (such as the original image) where image '%s' is "
                      "written, so it will be written under a different name, '%s' (that file will not be changed)") % (image.name, os.path.basename(absp)),
                )
            return rel, absp

        try:
            if kind == "file" and not self._readable(image, path, found, res.size):
                raise ValueError(T('The image file is broken or cannot be loaded as an image (%s)') % split_name(path))
            strip = None
            if (not use_alpha) and self.write and res.has_alpha is not False:
                strip = self._maybe_strip(image, kind, path)
            if strip is not None:
                w, h, buf = strip
                res.rel, res.abs_path = reserve(".png")
                res.converted = True
                res.has_alpha = False
                self._ensure_dir()
                self._write_rgb_png(w, h, buf, res.abs_path)
                self.notes.fixed(
                    T("Image '%s' has transparency (alpha), but this material does not use it. In MMD the image alpha "
                      'would become transparency as is, so it was written without alpha') % image.name,
                    T("Image '%s' has transparency (alpha), but this material does not use it. In MMD the image alpha "
                      'would become transparency as is, so it will be written without alpha') % image.name,
                )
            elif kind == "file":
                ext = os.path.splitext(path)[1].lower()
                pinfo = png_info(path) if ext == ".png" else None
                if ext in _COPY_EXTS and not (pinfo is not None and pinfo[0] == 16 and pinfo[2] == 0):
                    out_ext = _COPY_EXTS[ext]
                    res.rel, res.abs_path = reserve(out_ext, own_source=path)
                    if self.write:
                        self._ensure_dir()
                        _copy_file(path, res.abs_path)
                elif ext == ".png":
                    # 16ビットの PNG: MMD(DirectX9)は8ビットを基本にしているので、8ビットの PNG にそろえる(見た目は同じ)
                    res.rel, res.abs_path = reserve(".png")
                    res.converted = True
                    info = {}
                    if self.write:
                        self._ensure_dir()
                        info = self._convert_file_to_png(path, res.abs_path)
                    self.notes.fixed(
                        T("Image '%s' is a 16-bit PNG. It was written as an 8-bit PNG, which MMD can reliably read (it "
                          'looks the same)') % image.name,
                        T("Image '%s' is a 16-bit PNG. It will be written as an 8-bit PNG, which MMD can reliably read (it "
                          'looks the same)') % image.name,
                    )
                else:
                    res.rel, res.abs_path = reserve(".png")
                    res.converted = True
                    info = {}
                    if self.write:
                        self._ensure_dir()
                        info = self._convert_file_to_png(path, res.abs_path)
                    fmt_name = ext.lstrip(".").upper() or T('unknown')
                    if ext in (".tga", ".hdr"):
                        why_ja = T('MMD can read it, but PNG is safer')
                    else:
                        why_ja = T('MMD is likely unable to read it')
                    extra = ""
                    if info.get("linear"):
                        extra = T(' (float brightness was converted to the sRGB brightness seen on screen%s)') % (T('; brightness above 1.0 was clipped') if info.get("clipped") else "")
                    self.notes.fixed(
                        T("Image '%s' (%s format): %s, so it was converted to PNG and written%s") % (image.name, fmt_name, why_ja, extra),
                        T("Image '%s' (%s format): %s, so it will be converted to PNG and written%s") % (image.name, fmt_name, why_ja, extra),
                    )
            elif kind == "packed":
                fmt = image.file_format
                try:
                    pinfo = png_info_bytes(bytes(image.packed_file.data)[:33]) if fmt == "PNG" else None
                except Exception:  # noqa: BLE001
                    pinfo = None
                if fmt in _FORMAT_EXT and not (pinfo is not None and pinfo[0] == 16):
                    res.rel, res.abs_path = reserve(_FORMAT_EXT[fmt])
                    if self.write:
                        self._ensure_dir()
                        with open(res.abs_path, "wb") as f:
                            f.write(bytes(image.packed_file.data))
                else:
                    res.rel, res.abs_path = reserve(".png")
                    res.converted = True
                    if self.write:
                        self._ensure_dir()
                        self._save_copy_as_png(image, res.abs_path)
                self.notes.fixed(
                    T("Packed image '%s' (an image that was embedded in the .blend) was extracted as a file into the "
                      'textures folder') % image.name,
                    T("Packed image '%s' (an image embedded in the .blend) will be extracted as a file into the "
                      'textures folder') % image.name,
                )
            else:  # generated
                res.rel, res.abs_path = reserve(".png")
                res.converted = True
                if self.write:
                    self._ensure_dir()
                    self._save_copy_as_png(image, res.abs_path)
                self.notes.fixed(
                    T("Image '%s', generated inside Blender, was written as a PNG file") % image.name,
                    T("Image '%s', generated inside Blender, will be written as a PNG file") % image.name,
                )
        except OSError as exc:
            # 出力先に書けない(容量不足・権限・同期ソフトなど)。画像そのものの問題ではない
            res.status = "error"
            res.io_error = True
            res.rel = None
            res.message = io_error_text(exc)
            return res
        except Exception as exc:  # noqa: BLE001
            res.status = "error"
            res.rel = None
            res.message = str(exc)
            return res

        if res.size and max(res.size) > 4096:
            self.notes.warn(
                T("Image '%s' is large (%dx%d). With images over 4096px, MMD may become slow or fail to load them") % (image.name, res.size[0], res.size[1])
            )
        self.records.append({
            "file": res.rel,
            "source": ((found or path or image.name) if kind == "file"
                       else T("(image '%s' that was embedded in the .blend)") % image.name if kind == "packed"
                       else T('(generated in Blender)')),
            "kind": "converted" if res.converted else "copied",
        })
        return res

    @staticmethod
    def _readable(image, path, found, size):
        """元の画像ファイルを Blender が画像として読めるか(壊れた・中身が画像でないファイルを、そのままコピーしない)。"""
        try:
            if found is None and image.source == "FILE":
                return bool(size) and size[0] > 0 and size[1] > 0
            tmp = bpy.data.images.load(path, check_existing=False)
            try:
                return tmp.size[0] > 0 and tmp.size[1] > 0
            finally:
                bpy.data.images.remove(tmp)
        except Exception:  # noqa: BLE001
            return False

    def _maybe_strip(self, image, kind, path):
        """画像のアルファが実際に 1.0 でない部分を持っていれば (w, h, RGBA配列) を返す。そうでなければ None。"""
        tmp = None
        try:
            if kind == "file":
                ext = os.path.splitext(path)[1].lower()
                if ext in (".jpg", ".jpeg", ".bmp"):
                    return None
                tmp = bpy.data.images.load(path, check_existing=False)
                src = tmp
            else:
                src = image
            _ = src.size[0]
            if not src.has_data:
                src.reload()
            if src.is_float or src.depth not in (32,):
                return None
            w, h = src.size
            buf = np.empty(w * h * 4, dtype=np.float32)
            src.pixels.foreach_get(buf)
        except Exception:  # noqa: BLE001
            return None
        finally:
            if tmp is not None:
                bpy.data.images.remove(tmp)
        if buf[3::4].min() >= 0.999:
            return None
        return w, h, buf

    @staticmethod
    def _write_rgb_png(w, h, buf, dest):
        buf[3::4] = 1.0     # 巨大な画像でメモリを倍にしないよう、その場で書き換える(buf はここで使い捨て)
        out = bpy.data.images.new("s2p_noalpha", w, h, alpha=False)
        try:
            out.pixels.foreach_set(buf)
            out.filepath_raw = dest
            out.file_format = "PNG"
            out.save()
        finally:
            bpy.data.images.remove(out)

    def _convert_file_to_png(self, src, dest):
        """画像ファイルを PNG(8ビット)にして dest に書く。戻り値 {"linear": リニアの明るさを sRGB に直した, "clipped": 1.0 を超える分を切った}。"""
        img = bpy.data.images.load(src, check_existing=False)
        try:
            # 先に画素を読み込ませる（読み込み前に形式を変えると、データが空になる）
            _ = img.size[0]
            if not img.has_data:
                img.reload()
            if img.is_float:
                # EXR/HDR・16ビット PNG など。そのまま PNG として保存すると、リニアの値が画面用に直されないまま書かれて暗くなる。
                return self._save_float_as_srgb8(img, dest)
            img.file_format = "PNG"
            img.filepath_raw = dest
            img.save()
            return {}
        finally:
            bpy.data.images.remove(img)

    @staticmethod
    def _save_float_as_srgb8(img, dest):
        """浮動小数の画像を、Blender の『標準』ビュー(sRGB の画面)で見える明るさの8ビット PNG にして書く。"""
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        px = buf.reshape(-1, 4)
        alpha = px[:, 3].copy()
        has_alpha = img.depth in (64, 128) and float(alpha.min()) < 0.999
        rgb = px[:, :3]
        if has_alpha and getattr(img, "alpha_mode", "STRAIGHT") == "PREMUL":
            rgb = rgb / np.maximum(alpha, 1e-6)[:, None]       # 計算用に、アルファを掛けていない色に戻す(PNG は掛けない形で書く)
        rgb = np.nan_to_num(rgb, nan=0.0, posinf=1e6, neginf=0.0)
        clipped = bool(rgb.max() > 1.0 + 1e-4)
        rgb = np.clip(rgb, 0.0, 1.0)
        name = ""
        try:
            name = img.colorspace_settings.name
        except Exception:  # noqa: BLE001
            pass
        # Blender は浮動小数の画像(EXR・16ビット PNG など)を、色空間の設定に従ってリニアの値に直して持つ(sRGB の16ビット PNG もリニアになる)。
        # 画面で見える明るさ(sRGB)に戻して書く。Non-Color(色ではなくデータの画像)は値をそのまま書く。
        linear = name not in ("Non-Color", "Raw")
        if linear:
            rgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(rgb, 1.0 / 2.4) - 0.055)
        out_buf = np.empty((w * h, 4), dtype=np.float32)
        out_buf[:, :3] = rgb
        out_buf[:, 3] = alpha if has_alpha else 1.0
        out = bpy.data.images.new("s2p_float_png", w, h, alpha=has_alpha)
        try:
            out.alpha_mode = "STRAIGHT"
            out.pixels.foreach_set(out_buf.ravel())
            out.filepath_raw = dest
            out.file_format = "PNG"
            out.save()
        finally:
            bpy.data.images.remove(out)
        return {"linear": bool(linear), "clipped": clipped}

    @staticmethod
    def _save_copy_as_png(image, dest):
        if image.is_float:
            # 浮動小数(EXR など)の画像は、そのまま PNG にするとリニアの値が画面用に直されず暗くなる
            ImageExporter._save_float_as_srgb8(image, dest)
            return
        tmp = image.copy()
        try:
            tmp.file_format = "PNG"
            tmp.filepath_raw = dest
            tmp.save()
        finally:
            bpy.data.images.remove(tmp)


def _copy_file(src, dest):
    # 同じ場所への上書きコピーは避ける
    try:
        if os.path.exists(dest) and os.path.samefile(src, dest):
            return
    except OSError:
        pass
    with open(src, "rb") as fi, open(dest, "wb") as fo:
        while True:
            chunk = fi.read(1 << 20)
            if not chunk:
                break
            fo.write(chunk)
