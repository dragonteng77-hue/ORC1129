# -*- coding: utf-8 -*-
"""Groq OCR 文件整理(收據明細 / 一般文字 / 合約)→ Excel / ZIP / Telegram / LINE  +  AI 自由聊天(Streamlit 版)

部署:GitHub → Streamlit Community Cloud
金鑰只存在本次瀏覽連線的記憶體中;也可在 Cloud 的 Secrets 設定:
GROQ_API_KEY / TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID /
LINE_CHANNEL_ACCESS_TOKEN / LINE_GROUP_ID / OPENROUTER_API_KEY
"""
import base64
import io
import json
import os
import re
import time
import zipfile
from datetime import datetime

import fitz  # PyMuPDF(pip 套件名稱:pymupdf)
import pandas as pd
import requests
import streamlit as st
from groq import Groq
from openai import OpenAI
from PIL import Image

# ------------------------------------------------------------------ 常數
OCR_DEFAULT_MODEL = "qwen/qwen3.8-27b"
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
MAX_RAW_BYTES = 3 * 1024 * 1024
OK_MIMES = {"image/jpeg", "image/png", "image/webp"}
NON_CHAT_WORDS = ("whisper", "tts", "guard", "orpheus", "playai", "embed", "safeguard")
GROQ_FALLBACK_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
]

KINDS = ["收據明細", "一般文字", "合約"]
KIND_ICON = {"收據明細": "🧾", "一般文字": "📝", "合約": "📑"}
TEXT_LAYER_MIN = 20          # PDF 單頁文字層少於這個字數,視為掃描頁,改轉圖片 OCR
MAX_TEXT_CHARS = 12000       # 收據:文字層 PDF 單頁送給模型的字數上限
MAX_CONTRACT_CHARS = 24000   # 合約:送去擷取重點欄位的全文字數上限
TG_FILE_LIMIT = 49 * 1024 * 1024
LINE_TEXT_LIMIT = 4800
CONTRACT_FIELDS = ["合約名稱", "甲方", "乙方", "簽約日期", "合約期間", "合約金額",
                   "付款條件", "違約責任", "終止條款", "管轄法院", "其他重點"]

OCR_PROMPT = """
你是收據、帳單、明細的 OCR 與整理助手。請辨識(或閱讀)所提供內容中的所有文字,
並「只回傳一個 JSON 物件」(不要 markdown 圍欄、不要說明、不要輸出思考過程),格式如下:
{
  "店家": "",
  "日期": "",
  "明細": [{"品項": "", "數量": 1, "單價": 0, "金額": 0}],
  "小計": null,
  "折扣或稅額": null,
  "總計": null,
  "幣別": "",
  "原文": ["第一行文字", "第二行文字"]
}
規則:
1. 金額、數量、單價一律為純數字(不含貨幣符號與千分位逗號)。
2. 看不到的欄位填 null 或空字串;不要自行編造。
3. 「原文」依由上到下逐行列出所有偵測到的文字。
"""

PLAIN_PROMPT = """請辨識圖片中所有文字,依由上到下、由左到右的順序逐行輸出。
規則:每行文字單獨一行;只輸出辨識到的純文字,不要 JSON、不要 markdown、不要任何說明或思考過程;
看不清楚的字用「?」代替,不要自行編造。"""

CONTRACT_PROMPT = """
你是合約整理助手。以下是合約全文(依頁排列,以「【第N頁】」標示)。
請「只回傳一個 JSON 物件」(不要 markdown 圍欄、不要說明、不要輸出思考過程),格式如下:
{
  "合約名稱": "",
  "甲方": "",
  "乙方": "",
  "簽約日期": "",
  "合約期間": "",
  "合約金額": "",
  "付款條件": "",
  "違約責任": "",
  "終止條款": "",
  "管轄法院": "",
  "其他重點": "",
  "條款摘要": [{"條款": "第一條", "摘要": ""}]
}
規則:
1. 文件中找不到的欄位填空字串,不要自行編造。
2. 日期、金額照文件上的寫法,不要改寫格式。
3. 「條款摘要」列出主要條款,每條摘要不超過 60 字。
"""


# ------------------------------------------------------------------ 共用工具
def get_secret(name: str) -> str:
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""


def strip_think(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>")[0]
    return cleaned.strip()


def to_num(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = re.sub(r"[^\d.\-]", "", str(v))
    try:
        return float(s)
    except ValueError:
        return None


def fmt(x) -> str:
    if x is None:
        return "-"
    return f"{int(x):,}" if float(x).is_integer() else f"{x:,.2f}"


def safe_filename(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", name).strip("_") or "file"


def chunk_text(text: str, limit: int) -> list:
    chunks, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:                      # 單行過長就硬切
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(cur) + len(line) + 1 > limit:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        chunks.append(cur)
    return chunks


def numbered(lines) -> str:
    return "\n".join(f"{i}, {l}" for i, l in enumerate(lines, 1))


def resolve_model(picked: str, custom: str) -> str:
    """手動模型 ID 防呆:gsk_ 開頭是 API Key,不是模型 ID。"""
    c = (custom or "").strip()
    if c.startswith("gsk_"):
        st.error("⚠️ 這看起來是 Groq API Key(gsk_ 開頭),不是模型 ID,已忽略。"
                 "API Key 請填在側邊欄最上面的「Groq API Key」欄位。")
        return picked
    return c or picked


# ------------------------------------------------------------------ 讀檔 / OCR
def prepare_image(img_bytes: bytes, mime: str):
    if len(img_bytes) > MAX_RAW_BYTES or mime not in OK_MIMES:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img.thumbnail((2000, 2000))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        img_bytes, mime = buf.getvalue(), "image/jpeg"
    return base64.b64encode(img_bytes).decode("utf-8"), mime


def read_pdf(data: bytes, start: int, end: int):
    """回傳 (頁面清單, 總頁數)。有文字層的頁直接取字,掃描頁轉成 JPEG 圖片。"""
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        if doc.needs_pass:
            raise ValueError("PDF 有密碼保護,無法讀取")
        total = doc.page_count
        s = max(1, int(start))
        e = total if int(end) <= 0 else min(int(end), total)
        pages = []
        for i in range(s - 1, e):
            page = doc[i]
            txt = page.get_text("text").strip()
            if len(txt) >= TEXT_LAYER_MIN:
                pages.append({"page": i + 1, "text": txt, "img": None, "mime": None})
            else:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                pages.append({"page": i + 1, "text": None, "img": pix.tobytes("jpeg"), "mime": "image/jpeg"})
        return pages, total
    finally:
        doc.close()


@st.cache_data(show_spinner=False, max_entries=30)
def render_pdf_page(data: bytes, pno: int, zoom: float = 1.6) -> bytes:
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        return doc[pno].get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")
    finally:
        doc.close()


def is_rate_limit(e: Exception) -> bool:
    s = str(e).lower()
    return "429" in s or "rate limit" in s or "rate_limit" in s


def call_groq(client: Groq, model: str, content, max_tokens: int = 4096):
    """回傳 (模型原始回應, finish_reason)。遇到限流會等待後重試。"""
    base = dict(
        model=model,
        messages=[{"role": "user", "content": content}],
        temperature=0,
        max_completion_tokens=max_tokens,
        top_p=1,
        stream=False,
    )
    for attempt in range(3):
        try:
            try:  # qwen 系列:關閉思考模式
                resp = client.chat.completions.create(
                    **base, reasoning_effort="none", reasoning_format="hidden")
            except Exception as e1:
                if is_rate_limit(e1):
                    raise
                resp = client.chat.completions.create(**base)  # 其他模型不支援這兩個參數
            ch = resp.choices[0]
            return ch.message.content or "", ch.finish_reason
        except Exception as e:
            if is_rate_limit(e) and attempt < 2:
                time.sleep(5 * (attempt + 1))
                continue
            raise


def image_content(prompt: str, img_bytes: bytes, mime: str) -> list:
    b64, mime = prepare_image(img_bytes, mime)
    return [{"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]


def parse_json(text: str):
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b <= a:
        return None
    try:
        return json.loads(text[a:b + 1])
    except json.JSONDecodeError:
        return None


def clean_plain(raw: str) -> list:
    t = strip_think(raw)
    return [l.strip() for l in t.splitlines() if l.strip() and not l.strip().startswith("```")]


def normalize(data, raw: str) -> dict:
    empty = {"店家": "", "日期": "", "明細": [], "小計": None,
             "折扣或稅額": None, "總計": None, "幣別": "", "原文": []}
    if not isinstance(data, dict):
        empty["原文"] = [l.strip() for l in raw.splitlines() if l.strip()]
        return empty
    items = []
    for it in data.get("明細") or []:
        if not isinstance(it, dict):
            continue
        qty, unit, amt = to_num(it.get("數量")), to_num(it.get("單價")), to_num(it.get("金額"))
        if amt is None and qty is not None and unit is not None:
            amt = round(qty * unit, 2)
        items.append({"品項": str(it.get("品項", "")).strip(),
                      "數量": qty, "單價": unit, "金額": amt})
    lines = data.get("原文") or []
    if isinstance(lines, str):
        lines = lines.splitlines()
    return {
        "店家": str(data.get("店家") or "").strip(),
        "日期": str(data.get("日期") or "").strip(),
        "明細": items,
        "小計": to_num(data.get("小計")),
        "折扣或稅額": to_num(data.get("折扣或稅額")),
        "總計": to_num(data.get("總計")),
        "幣別": str(data.get("幣別") or "").strip(),
        "原文": [str(x) for x in lines],
    }


def normalize_contract(data) -> dict:
    fields, clauses = {k: "" for k in CONTRACT_FIELDS}, []
    if isinstance(data, dict):
        for k in CONTRACT_FIELDS:
            v = data.get(k)
            if isinstance(v, (list, tuple)):
                v = "；".join(str(x) for x in v)
            elif isinstance(v, dict):
                v = json.dumps(v, ensure_ascii=False)
            fields[k] = "" if v is None else str(v).strip()
        for c in data.get("條款摘要") or []:
            if isinstance(c, dict):
                clauses.append({"條款": str(c.get("條款", "")).strip(),
                                "摘要": str(c.get("摘要", "")).strip()})
    return {"fields": fields, "clauses": clauses}


def items_sum(d: dict):
    vals = [i["金額"] for i in d["明細"] if i["金額"] is not None]
    return sum(vals) if vals else None


def entry_total(e: dict):
    vals = [items_sum(r["data"]) for r in e["receipts"]]
    vals = [v for v in vals if v is not None]
    return sum(vals) if vals else None


def page_lines(client, model, entry, pg, label) -> list:
    """一頁的逐行文字:有文字層直接取,否則呼叫視覺模型。"""
    if pg["text"]:
        return [l.strip() for l in pg["text"].splitlines() if l.strip()]
    raw, fin = call_groq(client, model, image_content(PLAIN_PROMPT, pg["img"], pg["mime"]))
    entry["raw"].append({"label": label, "finish": fin, "text": raw})
    if fin == "length":
        entry["errors"].append(f"{label}:模型輸出被截斷,可能漏字")
    return clean_plain(raw)


def process_file(client, model, key, f, kind, start, end, tick) -> dict:
    data = f.getvalue()
    is_pdf = f.name.lower().endswith(".pdf") or f.type == "application/pdf"
    entry = {"key": key, "kind": kind, "is_pdf": is_pdf, "n_pages": 1,
             "pages": [], "receipts": [], "contract": None, "raw": [], "errors": []}
    try:
        if is_pdf:
            pages, entry["n_pages"] = read_pdf(data, start, end)
        else:
            pages = [{"page": 1, "text": None, "img": data, "mime": f.type or "image/jpeg"}]
        if not pages:
            raise ValueError("指定的頁數範圍內沒有頁面")
    except Exception as ex:
        entry["errors"].append(f"讀取失敗:{ex}")
        return entry

    for pg in pages:
        label = f"{key} 第{pg['page']}頁" if is_pdf else key
        tick(f"{label}({'文字層' if pg['text'] else '視覺辨識'})")
        try:
            if kind == "收據明細":
                if pg["text"]:
                    content = OCR_PROMPT + "\n\n【以下為文件的文字內容】\n" + pg["text"][:MAX_TEXT_CHARS]
                else:
                    content = image_content(OCR_PROMPT, pg["img"], pg["mime"])
                raw, fin = call_groq(client, model, content)
                entry["raw"].append({"label": label, "finish": fin, "text": raw})
                if fin == "length":
                    entry["errors"].append(f"{label}:模型輸出被截斷,JSON 可能不完整")
                cleaned = strip_think(raw)
                d = normalize(parse_json(cleaned), cleaned)
                if not d["原文"] and pg["text"]:
                    d["原文"] = [l.strip() for l in pg["text"].splitlines() if l.strip()]
                entry["receipts"].append({"label": label, "page": pg["page"], "data": d})
            else:  # 一般文字 / 合約:先取得逐行原文
                entry["pages"].append({"page": pg["page"],
                                       "lines": page_lines(client, model, entry, pg, label)})
        except Exception as ex:
            entry["errors"].append(f"{label} 失敗:{ex}")

    if kind == "合約":
        full = "\n\n".join(f"【第{p['page']}頁】\n" + "\n".join(p["lines"]) for p in entry["pages"])
        if full.strip():
            tick(f"{key}:擷取合約重點欄位")
            try:
                if len(full) > MAX_CONTRACT_CHARS:
                    entry["errors"].append(f"全文超過 {MAX_CONTRACT_CHARS} 字,重點欄位只依前段內容擷取")
                raw, fin = call_groq(client, model, CONTRACT_PROMPT + "\n\n" + full[:MAX_CONTRACT_CHARS])
                entry["raw"].append({"label": f"{key} 合約重點擷取", "finish": fin, "text": raw})
                if fin == "length":
                    entry["errors"].append("合約重點擷取輸出被截斷,JSON 可能不完整")
                entry["contract"] = normalize_contract(parse_json(strip_think(raw)))
            except Exception as ex:
                entry["errors"].append(f"合約重點擷取失敗:{ex}")
        if entry["contract"] is None:
            entry["contract"] = normalize_contract(None)
    return entry


# ------------------------------------------------------------------ 摘要文字
def receipt_block(label: str, d: dict) -> str:
    lines = [f"🧾 {label}"]
    if d["店家"]:
        lines.append(f"🏪 店家:{d['店家']}")
    if d["日期"]:
        lines.append(f"📅 日期:{d['日期']}")
    lines.append("────────────")
    if d["明細"]:
        for i, it in enumerate(d["明細"], 1):
            qty = f" ×{fmt(it['數量'])}" if it["數量"] is not None else ""
            lines.append(f"{i}. {it['品項'] or '(無品名)'}{qty}  {fmt(it['金額'])}")
    else:
        lines.append("(未解析出明細,以下為原文)")
        lines += [f"{i}, {l}" for i, l in enumerate(d["原文"][:10], 1)]
    s = items_sum(d)
    if s is not None:
        lines.append(f"🧮 明細加總:{fmt(s)}")
    if d["折扣或稅額"] is not None:
        lines.append(f"🏷️ 折扣/稅額:{fmt(d['折扣或稅額'])}")
    if d["總計"] is not None:
        lines.append(f"💰 單據總計:{fmt(d['總計'])}")
    return "\n".join(lines)


def build_summary(results: dict) -> str:
    parts = []
    grand, has_receipt = 0.0, False
    for key, e in results.items():
        if e["kind"] == "收據明細":
            for r in e["receipts"]:
                parts.append(receipt_block(r["label"], r["data"]))
            t = entry_total(e)
            if t is not None:
                grand += t
                has_receipt = True
            if not e["receipts"]:
                parts.append(f"🧾 {key}\n(處理失敗:{'; '.join(e['errors'])[:200]})")
        elif e["kind"] == "一般文字":
            all_lines = [l for p in e["pages"] for l in p["lines"]]
            block = [f"📝 {key}(共 {len(all_lines)} 行)", "────────────"]
            block += [f"{i}, {l}" for i, l in enumerate(all_lines[:15], 1)]
            if len(all_lines) > 15:
                block.append("…(完整內容請看 Excel)")
            parts.append("\n".join(block))
        else:
            c = e["contract"] or {"fields": {}, "clauses": []}
            block = [f"📑 {key}(合約)", "────────────"]
            for k, v in c["fields"].items():
                if v:
                    block.append(f"{k}:{v[:120]}")
            if len(block) == 2:
                block.append("(未擷取到重點欄位,請看 Excel 全文)")
            block.append("※ 以上由 AI 擷取,請人工核對原文")
            parts.append("\n".join(block))
    head = f"📊 共 {len(results)} 個檔案"
    if has_receipt:
        head += f",收據明細加總合計:{fmt(grand)}"
    return head + "\n\n" + "\n\n".join(parts)


# ------------------------------------------------------------------ Excel / ZIP
def entry_rows(e: dict) -> list:
    rows = []
    if e["kind"] == "收據明細":
        for r in e["receipts"]:
            rows += [(r["page"], i, l) for i, l in enumerate(r["data"]["原文"], 1)]
    else:
        for p in e["pages"]:
            rows += [(p["page"], i, l) for i, l in enumerate(p["lines"], 1)]
    return rows


def entry_brief(e: dict) -> str:
    if e["kind"] == "收據明細":
        shops = "、".join(dict.fromkeys(r["data"]["店家"] for r in e["receipts"] if r["data"]["店家"]))
        return f"店家:{shops or '-'}|明細加總:{fmt(entry_total(e))}"
    if e["kind"] == "一般文字":
        return f"共 {sum(len(p['lines']) for p in e['pages'])} 行"
    f = (e["contract"] or {"fields": {}})["fields"]
    bits = [f.get("合約名稱", ""), f"甲方:{f['甲方']}" if f.get("甲方") else "",
            f"乙方:{f['乙方']}" if f.get("乙方") else ""]
    return "|".join(b for b in bits if b) or "(未擷取到重點欄位)"


def build_xlsx(results: dict, files: dict) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    FN = "Microsoft JhengHei"
    wb = Workbook()
    hfont = Font(name=FN, bold=True, color="FFFFFF", size=11)
    hfill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    bfont = Font(name=FN, size=11)
    thin = Side(style="thin")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def header(sheet, cols, row=1):
        for c, h in enumerate(cols, 1):
            cell = sheet.cell(row=row, column=c, value=h)
            cell.font, cell.fill, cell.border = hfont, hfill, border
            cell.alignment = Alignment(horizontal="center", vertical="center")

    def put(sheet, r, c, v, wrap=False, num=False):
        cell = sheet.cell(row=r, column=c, value=v)
        cell.font, cell.border = bfont, border
        if wrap:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        if num:
            cell.number_format = "#,##0.##"
        return cell

    def link(sheet, r, c, key):
        safe = files[key]["safe"]
        cell = sheet.cell(row=r, column=c, value=f'=HYPERLINK("原檔/{safe}","開啟原檔")')
        cell.font = Font(name=FN, color="0563C1", underline="single")
        cell.border = border

    def widths(sheet, ws_):
        for col, w in zip("ABCDEFGHIJ", ws_):
            sheet.column_dimensions[col].width = w

    # ---- 總覽
    ov = wb.active
    ov.title = "總覽"
    header(ov, ["編號", "檔名", "文件類型", "頁數", "摘要", "狀態", "原檔連結"])
    for i, (key, e) in enumerate(results.items(), 1):
        status = "完成" if not e["errors"] else "⚠ " + ";".join(e["errors"])[:200]
        for c, v in enumerate([i, key, e["kind"], e["n_pages"], entry_brief(e), status], 1):
            put(ov, i + 1, c, v, wrap=(c in (5, 6)))
        link(ov, i + 1, 7, key)
    widths(ov, [6, 30, 12, 8, 50, 40, 12])
    used = {"總覽", "明細總表", "合約重點"}

    # ---- 明細總表
    rec_entries = [(k, e) for k, e in results.items() if e["kind"] == "收據明細"]
    if rec_entries:
        ws = wb.create_sheet("明細總表")
        header(ws, ["來源檔案", "項目", "店家", "日期", "品項", "數量", "單價", "金額", "原檔連結"])
        r = 2
        for key, e in rec_entries:
            for rc in e["receipts"]:
                d = rc["data"]
                items = d["明細"] or [{"品項": "(未解析出明細,請看該檔工作表的原文)",
                                      "數量": None, "單價": None, "金額": None}]
                for it in items:
                    row = [key, rc["label"], d["店家"], d["日期"], it["品項"], it["數量"], it["單價"], it["金額"]]
                    for c, v in enumerate(row, 1):
                        put(ws, r, c, v, num=(c >= 6))
                    link(ws, r, 9, key)
                    r += 1
        if r > 2:
            ws.cell(row=r, column=7, value="合計").font = Font(name=FN, bold=True)
            tot = ws.cell(row=r, column=8, value=f"=SUM(H2:H{r - 1})")
            tot.font = Font(name=FN, bold=True)
            tot.number_format = "#,##0.##"
        widths(ws, [24, 28, 18, 14, 30, 8, 12, 12, 12])

    # ---- 合約重點
    con_entries = [(k, e) for k, e in results.items() if e["kind"] == "合約"]
    if con_entries:
        ws = wb.create_sheet("合約重點")
        note = ws.cell(row=1, column=1, value="※ 以下欄位由 AI 擷取,請人工核對原文(原文見各檔工作表或點「開啟原檔」)")
        note.font = Font(name=FN, bold=True, color="C00000")
        header(ws, ["來源檔案", "類別", "欄位 / 條款", "內容", "原檔連結"], row=2)
        r = 3
        for key, e in con_entries:
            c_ = e["contract"] or {"fields": {}, "clauses": []}
            rows = [("重點欄位", k, v) for k, v in c_["fields"].items()]
            rows += [("條款摘要", c["條款"], c["摘要"]) for c in c_["clauses"]]
            for cat, name, val in rows:
                for c, v in enumerate([key, cat, name, val], 1):
                    put(ws, r, c, v, wrap=True)
                link(ws, r, 5, key)
                r += 1
        widths(ws, [28, 10, 18, 80, 12])

    # ---- 每個檔案一個「原文」工作表
    for key, e in results.items():
        base = re.sub(r"[\[\]:*?/\\]", "_", os.path.splitext(key)[0])[:31] or "sheet"
        sheet, n = base, 1
        while sheet in used:
            suf = f"_{n}"
            sheet = base[: 31 - len(suf)] + suf
            n += 1
        used.add(sheet)
        s = wb.create_sheet(title=sheet)
        header(s, ["頁", "行號", "原文", "原檔連結"])
        link(s, 2, 4, key)
        for i, (pno, ln, text) in enumerate(entry_rows(e), 2):
            put(s, i, 1, pno)
            put(s, i, 2, ln)
            put(s, i, 3, text, wrap=True)
        widths(s, [6, 8, 80, 12])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def build_zip(xlsx_bytes: bytes, results: dict, files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("整理結果.xlsx", xlsx_bytes)
        for key in results:
            z.writestr(f"原檔/{files[key]['safe']}", files[key]["bytes"])
    return buf.getvalue()


# ------------------------------------------------------------------ Telegram
def tg_call(token: str, method: str, **kw) -> dict:
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/{method}", timeout=120, **kw)
        return r.json()
    except Exception as e:
        return {"ok": False, "description": str(e)}


def tg_send_text(token: str, chat_id: str, text: str) -> dict:
    last = {"ok": True}
    for c in chunk_text(text, 4000):
        last = tg_call(token, "sendMessage", data={"chat_id": chat_id, "text": c})
        if not last.get("ok"):
            break
    return last


def tg_send_file(token: str, chat_id: str, name: str, data: bytes, as_photo: bool = False) -> dict:
    if len(data) > TG_FILE_LIMIT:
        return {"ok": False, "description": f"檔案超過 Telegram 機器人上限(約 50MB):{len(data) / 1048576:.1f}MB"}
    if as_photo:
        r = tg_call(token, "sendPhoto", data={"chat_id": chat_id, "caption": name[:200]},
                    files={"photo": (name, data)})
        if r.get("ok"):
            return r  # 圖片太大或格式不符時,下面改用文件方式
    return tg_call(token, "sendDocument", data={"chat_id": chat_id, "caption": name[:200]},
                   files={"document": (name, data)})


# ------------------------------------------------------------------ LINE(只傳文字 + 連結)
def line_call(token: str, method: str, url: str, **kw) -> dict:
    try:
        r = requests.request(method, url, headers={"Authorization": f"Bearer {token}"}, timeout=60, **kw)
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code == 200:
            return {"ok": True, **body}
        detail = "; ".join(d.get("message", "") for d in body.get("details", []) if isinstance(d, dict))
        return {"ok": False, "description": f"HTTP {r.status_code} {body.get('message', '')} {detail}".strip()}
    except Exception as e:
        return {"ok": False, "description": str(e)}


def line_push_text(token: str, to: str, text: str) -> dict:
    chunks = chunk_text(text, LINE_TEXT_LIMIT)
    if len(chunks) > 5:  # LINE 一次最多 5 則訊息
        chunks = chunks[:5]
        chunks[4] = chunks[4].rstrip() + "\n…(內容過長已截斷,完整請看 Telegram / Excel)"
    msgs = [{"type": "text", "text": c.rstrip()} for c in chunks]
    return line_call(token, "POST", "https://api.line.me/v2/bot/message/push",
                     json={"to": to, "messages": msgs})


# ------------------------------------------------------------------ 模型清單
@st.cache_data(ttl=600, show_spinner=False)
def list_groq_models(api_key: str) -> list:
    try:
        ids = [m.id for m in Groq(api_key=api_key).models.list().data]
        ids = [i for i in ids if not any(w in i.lower() for w in NON_CHAT_WORDS)]
        return sorted(ids) or GROQ_FALLBACK_MODELS
    except Exception:
        return GROQ_FALLBACK_MODELS


@st.cache_data(ttl=600, show_spinner=False)
def list_openrouter_free() -> list:
    try:
        data = requests.get(f"{OPENROUTER_BASE}/models", timeout=30).json()["data"]
    except Exception:
        return []
    out = []
    for m in data:
        p = m.get("pricing") or {}
        try:
            free = float(p.get("prompt", 1)) == 0 and float(p.get("completion", 1)) == 0
        except (TypeError, ValueError):
            free = False
        outs = (m.get("architecture") or {}).get("output_modalities") or ["text"]
        if free and "text" in outs and "image" not in outs:
            out.append(m["id"])
    return sorted(out)


# ------------------------------------------------------------------ 頁面
st.set_page_config(page_title="Groq OCR 文件整理", page_icon="🧾", layout="wide")

for k, v in {"results": {}, "files": {}, "xlsx": None, "zip": None, "stamp": "", "messages": []}.items():
    st.session_state.setdefault(k, v)

# ---- 側邊欄
with st.sidebar:
    st.header("⚙️ 設定")
    groq_key = st.text_input("Groq API Key", type="password",
                             placeholder="已由 Secrets 提供" if get_secret("GROQ_API_KEY") else "gsk_...",
                             help="https://console.groq.com/keys") or get_secret("GROQ_API_KEY")
    ocr_options = list_groq_models(groq_key) if groq_key else GROQ_FALLBACK_MODELS
    ocr_options = [OCR_DEFAULT_MODEL] + [m for m in ocr_options if m != OCR_DEFAULT_MODEL]
    ocr_pick = st.selectbox("Groq 模型(OCR 需支援圖片)", ocr_options)
    ocr_custom = st.text_input("或手動輸入模型 ID(留空則使用選單)", key="ocr_custom")
    ocr_model = resolve_model(ocr_pick, ocr_custom)
    show_raw = st.checkbox("🐞 顯示模型原始回應(除錯區)", value=False,
                           help="辨識結果怪怪的、明細是空的時候打開,可直接看到模型回了什麼")

    st.divider()
    st.subheader("Telegram")
    tg_token = st.text_input("Telegram Bot Token", type="password") or get_secret("TELEGRAM_BOT_TOKEN")
    tg_chat = st.text_input("Telegram Chat ID") or get_secret("TELEGRAM_CHAT_ID")
    if st.button("測試 Telegram 連線"):
        if not tg_token or not tg_chat:
            st.error("請先填入 Bot Token 與 Chat ID")
        else:
            me = tg_call(tg_token, "getMe")
            if not me.get("ok"):
                st.error(f"Token 無效:{me.get('description')}")
            else:
                res = tg_send_text(tg_token, tg_chat, "✅ Telegram 連線測試成功!")
                if res.get("ok"):
                    st.success(f"已發送測試訊息(Bot:@{me['result'].get('username')})")
                else:
                    st.error(f"發送失敗:{res.get('description')}")
    st.caption("Telegram 推送內容")
    send_text = st.checkbox("文字摘要", value=True)
    send_img = st.checkbox("原圖 / 原檔", value=False)
    send_xlsx = st.checkbox("XLSX 檔案", value=True)
    send_zip = st.checkbox("ZIP 打包(Excel + 原檔)", value=False)

    st.divider()
    st.subheader("LINE(只傳文字摘要 + 連結)")
    line_token = st.text_input("LINE Channel Access Token", type="password") or get_secret("LINE_CHANNEL_ACCESS_TOKEN")
    line_group = st.text_input("LINE 群組 ID(C 開頭)", placeholder="Cxxxxxxxxxxxxxxxx") or get_secret("LINE_GROUP_ID")
    line_links = st.text_area("附加連結(可選,每行一個)", placeholder="Excel 雲端連結:https://...", height=80)
    if line_group and not re.fullmatch(r"C[0-9a-fA-F]{32}", line_group.strip()):
        st.warning("群組 ID 通常是 C 開頭、共 33 個字元;U 開頭是個人 User ID,會變成傳給個人。")
    if st.button("測試 LINE 連線"):
        if not line_token or not line_group:
            st.error("請先填入 Channel Access Token 與群組 ID")
        else:
            info = line_call(line_token, "GET", "https://api.line.me/v2/bot/info")
            if not info.get("ok"):
                st.error(f"Token 無效:{info.get('description')}")
            else:
                res = line_push_text(line_token, line_group.strip(), "✅ LINE 連線測試成功!")
                if res.get("ok"):
                    st.success(f"已發送測試訊息(Bot:{info.get('displayName', '')})")
                else:
                    st.error(f"發送失敗:{res.get('description')}(請確認機器人已加入該群組)")
    st.caption("金鑰只存在本次瀏覽連線的記憶體中,不會寫入程式碼或 GitHub。")

st.title("🧾 Groq OCR 文件整理 → Excel / Telegram / LINE")
tab_ocr, tab_chat = st.tabs(["🧾 OCR 文件整理", "💬 AI 自由聊天"])


def show_original(idx: int, key: str):
    f = st.session_state.files[key]
    with st.popover("📄 查看原檔"):
        if f["is_pdf"]:
            n = max(1, f["n_pages"])
            p = st.number_input("頁碼", 1, n, 1, key=f"pv_{idx}") if n > 1 else 1
            try:
                st.image(render_pdf_page(f["bytes"], int(p) - 1), width=700)
            except Exception as ex:
                st.error(f"無法顯示:{ex}")
        else:
            st.image(f["bytes"], width=700)
        st.download_button("下載原檔", f["bytes"], file_name=f["name"], key=f"dlo_{idx}")


def show_entry(idx: int, key: str, e: dict):
    with st.container(border=True):
        st.markdown(f"#### {KIND_ICON[e['kind']]} {key}　·　{e['kind']}"
                    + (f"　·　共 {e['n_pages']} 頁" if e["is_pdf"] else ""))
        for err in e["errors"]:
            st.warning(err)

        if e["kind"] == "收據明細":
            for r in e["receipts"]:
                d = r["data"]
                head = r["label"] + (f"|{d['店家']}" if d["店家"] else "") + (f"|{d['日期']}" if d["日期"] else "")
                st.caption(head)
                if d["明細"]:
                    st.dataframe(pd.DataFrame(d["明細"]), hide_index=True)
                    if d["原文"]:
                        with st.popover("查看原文逐行"):
                            st.text(numbered(d["原文"]))
                else:  # 明細是空的:直接顯示原文,不收進小視窗
                    st.info("未解析出明細,改為直接顯示原文:")
                    if d["原文"]:
                        st.text(numbered(d["原文"]))
                    else:
                        raw = next((x["text"] for x in e["raw"] if x["label"] == r["label"]), "")
                        st.text(raw or "(模型沒有回傳內容)")
                s = items_sum(d)
                st.write(f"🧮 明細加總:**{fmt(s)}**"
                         + (f"　💰 單據總計:**{fmt(d['總計'])}**" if d["總計"] is not None else "")
                         + (f"　🏷️ 折扣/稅額:**{fmt(d['折扣或稅額'])}**" if d["折扣或稅額"] is not None else ""))

        elif e["kind"] == "一般文字":
            if not any(p["lines"] for p in e["pages"]):
                st.info("沒有辨識到文字。可打開側邊欄的「顯示模型原始回應」查看。")
            for p in e["pages"]:
                if e["is_pdf"]:
                    st.caption(f"── 第 {p['page']} 頁 ──")
                st.text(numbered(p["lines"]))

        else:  # 合約
            c = e["contract"] or {"fields": {}, "clauses": []}
            st.caption("※ 重點欄位由 AI 擷取,請人工核對原文")
            st.dataframe(pd.DataFrame([{"欄位": k, "內容": v} for k, v in c["fields"].items()]), hide_index=True)
            if c["clauses"]:
                st.markdown("**條款摘要**")
                st.dataframe(pd.DataFrame(c["clauses"]), hide_index=True)
            with st.expander("合約全文(逐行)"):
                for p in e["pages"]:
                    st.caption(f"── 第 {p['page']} 頁 ──")
                    st.text(numbered(p["lines"]))

        if show_raw:
            with st.expander("🐞 模型原始回應(除錯)", expanded=True):
                if not e["raw"]:
                    st.caption("這個檔案沒有呼叫模型(直接讀取 PDF 文字層),所以沒有原始回應。")
                for r in e["raw"]:
                    st.caption(f"{r['label']}|finish_reason = {r['finish']}")
                    st.code(r["text"] or "(空白)", language=None)

        show_original(idx, key)


# ================================================================== OCR 分頁
with tab_ocr:
    uploaded = st.file_uploader("上傳圖片或 PDF(可一次多選)",
                                type=["jpg", "jpeg", "png", "webp", "bmp", "pdf"],
                                accept_multiple_files=True)
    kinds, pg_start, pg_end = {}, 1, 0
    if uploaded:
        st.markdown("**各檔案的文件類型**")
        for i, f in enumerate(uploaded):
            pdf = f.name.lower().endswith(".pdf")
            c1, c2 = st.columns([3, 2])
            c1.write(f"{'📄' if pdf else '🖼️'} {f.name}")
            kinds[i] = c2.selectbox("文件類型", KINDS, index=2 if pdf else 0,
                                    key=f"kind_{i}_{f.name}_{f.size}", label_visibility="collapsed")
        if any(f.name.lower().endswith(".pdf") for f in uploaded):
            c1, c2 = st.columns(2)
            pg_start = c1.number_input("PDF 起始頁", 1, 9999, 1)
            pg_end = c2.number_input("PDF 結束頁(0 = 到最後一頁)", 0, 9999, 0,
                                     help="頁數多的掃描檔會比較慢,也較容易碰到 Groq 的額度限制,可分段處理")
        imgs = [f for f in uploaded if not f.name.lower().endswith(".pdf")]
        if imgs:
            with st.expander(f"已上傳 {len(imgs)} 張圖片(預覽)"):
                cols = st.columns(min(len(imgs), 5))
                for i, f in enumerate(imgs):
                    cols[i % len(cols)].image(f.getvalue(), caption=f.name, width=160)

    if st.button("① 開始辨識並整理", type="primary", disabled=not uploaded):
        if not groq_key:
            st.error("請先在側邊欄輸入 Groq API Key。")
        else:
            client = Groq(api_key=groq_key)
            results, files = {}, {}
            total = len(uploaded)
            bar = st.progress(0.0, text="準備中...")
            for idx, f in enumerate(uploaded, 1):
                name, n = f.name, 2
                while name in results:
                    name = f"{os.path.splitext(f.name)[0]}_{n}{os.path.splitext(f.name)[1]}"
                    n += 1

                def tick(msg, _i=idx):
                    bar.progress((_i - 1) / total, text=f"[{_i}/{total}] {msg}")

                tick(f"處理中:{name}")
                e = process_file(client, ocr_model, name, f, kinds.get(idx - 1, "收據明細"),
                                 pg_start, pg_end, tick)
                results[name] = e
                files[name] = {"name": f.name, "bytes": f.getvalue(), "is_pdf": e["is_pdf"],
                               "n_pages": e["n_pages"], "safe": f"{idx:02d}_{safe_filename(name)}"}
            bar.progress(1.0, text="完成")
            with st.spinner("產生 Excel / ZIP..."):
                xlsx = build_xlsx(results, files)
                st.session_state.update(results=results, files=files, xlsx=xlsx,
                                        zip=build_zip(xlsx, results, files),
                                        stamp=datetime.now().strftime("%Y%m%d_%H%M%S"))

    results = st.session_state.results
    if results:
        grand = sum(t for t in (entry_total(e) for e in results.values()) if t is not None)
        c1, c2 = st.columns(2)
        c1.metric("檔案數", len(results))
        c2.metric("收據明細加總合計", fmt(grand))

        for idx, (key, e) in enumerate(results.items()):
            show_entry(idx, key, e)

        st.divider()
        stamp = st.session_state.stamp
        d1, d2 = st.columns(2)
        d1.download_button("💾 下載 XLSX", data=st.session_state.xlsx,
                           file_name=f"ocr_result_{stamp}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        d2.download_button("📦 下載 ZIP(Excel + 原檔,連結可用)", data=st.session_state.zip,
                           file_name=f"ocr_result_{stamp}.zip", mime="application/zip")
        st.caption("Excel 裡的「開啟原檔」連結指向同一資料夾下的「原檔」資料夾:請先把 ZIP 解壓縮,"
                   "再用解壓後的 Excel 點連結。單獨下載的 XLSX 旁邊沒有原檔,連結會打不開。")

        st.divider()
        b1, b2 = st.columns(2)
        if b1.button("② 推送到 Telegram"):
            if not tg_token or not tg_chat:
                st.error("請先在側邊欄填入 Telegram Bot Token 與 Chat ID。")
            elif not (send_text or send_img or send_xlsx or send_zip):
                st.warning("請至少勾選一種推送內容。")
            else:
                with st.spinner("推送中..."):
                    logs = []
                    if send_text:
                        logs.append(("文字摘要", tg_send_text(tg_token, tg_chat, build_summary(results))))
                    if send_img:
                        for key in results:
                            f = st.session_state.files[key]
                            logs.append((f"原檔 {key}", tg_send_file(tg_token, tg_chat, f["name"], f["bytes"],
                                                                    as_photo=not f["is_pdf"])))
                    if send_xlsx:
                        logs.append(("XLSX 檔案", tg_send_file(tg_token, tg_chat, f"ocr_result_{stamp}.xlsx",
                                                              st.session_state.xlsx)))
                    if send_zip:
                        logs.append(("ZIP 打包", tg_send_file(tg_token, tg_chat, f"ocr_result_{stamp}.zip",
                                                             st.session_state.zip)))
                for label, r in logs:
                    if r.get("ok"):
                        st.success(f"✅ Telegram:{label} 已送出")
                    else:
                        st.error(f"❌ Telegram:{label} 失敗:{r.get('description')}")

        if b2.button("③ 推送到 LINE 群組(文字摘要 + 連結)"):
            if not line_token or not line_group:
                st.error("請先在側邊欄填入 LINE Channel Access Token 與群組 ID。")
            else:
                msg = build_summary(results)
                if line_links.strip():
                    msg += "\n\n🔗 相關連結:\n" + line_links.strip()
                with st.spinner("推送中..."):
                    r = line_push_text(line_token, line_group.strip(), msg)
                if r.get("ok"):
                    st.success("✅ LINE:文字摘要已送出")
                else:
                    st.error(f"❌ LINE 失敗:{r.get('description')}")

# ================================================================== 聊天分頁
with tab_chat:
    with st.expander("🤖 模型與參數", expanded=not st.session_state.messages):
        provider = st.radio("服務來源", ["Groq(開源模型)", "OpenRouter(免費模型)"], horizontal=True)
        is_groq = provider.startswith("Groq")
        if is_groq:
            models = list_groq_models(groq_key) if groq_key else GROQ_FALLBACK_MODELS
            if not groq_key:
                st.caption("填入側邊欄的 Groq API Key 後,選單會自動載入你帳號可用的全部模型。")
            or_key = ""
        else:
            or_key = st.text_input("OpenRouter API Key", type="password",
                                   placeholder="已由 Secrets 提供" if get_secret("OPENROUTER_API_KEY") else "sk-or-...",
                                   help="https://openrouter.ai/keys(免費帳號即可使用 :free 模型)"
                                   ) or get_secret("OPENROUTER_API_KEY")
            models = list_openrouter_free()
            if not models:
                st.warning("暫時無法取得 OpenRouter 免費模型清單,可在下方手動輸入模型 ID。")
        picked = st.selectbox(f"模型(共 {len(models)} 個)", models) if models else ""
        custom = st.text_input("或手動輸入模型 ID(留空則使用選單)", key="chat_custom")
        chat_model = resolve_model(picked, custom)
        temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)
        sys_prompt = st.text_area("系統提示詞", value="你是一位樂於助人的助理,請用繁體中文回答。")
        use_ocr_ctx = st.checkbox("把最近一次 OCR 結果帶入對話", value=False,
                                  disabled=not st.session_state.results)
        if st.button("🗑️ 清除對話"):
            st.session_state.messages = []
            st.rerun()

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    if prompt := st.chat_input("輸入訊息..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            holder, full = st.empty(), None
            if not chat_model:
                holder.warning("請先選擇或輸入模型。")
            elif is_groq and not groq_key:
                holder.warning("請先在側邊欄輸入 Groq API Key。")
            elif not is_groq and not or_key:
                holder.warning("請先輸入 OpenRouter API Key。")
            else:
                try:
                    client = Groq(api_key=groq_key) if is_groq else OpenAI(base_url=OPENROUTER_BASE, api_key=or_key)
                    system = sys_prompt
                    if use_ocr_ctx and st.session_state.results:
                        system += "\n\n以下是使用者最近一次 OCR 整理的結果,可供參考:\n" + build_summary(st.session_state.results)[:12000]
                    msgs = [{"role": "system", "content": system}] + st.session_state.messages[-20:]
                    stream = client.chat.completions.create(
                        model=chat_model, messages=msgs, temperature=temperature, stream=True)
                    acc = ""
                    holder.markdown("思考中…")
                    for chunk in stream:
                        if not chunk.choices:
                            continue
                        acc += chunk.choices[0].delta.content or ""
                        shown = strip_think(acc)
                        if shown:
                            holder.markdown(shown + "▌")
                    full = strip_think(acc)
                    holder.markdown(full or "(模型沒有回傳內容)")
                except Exception as e:
                    holder.error(f"呼叫失敗:{e}")
        if full:
            st.session_state.messages.append({"role": "assistant", "content": full})
