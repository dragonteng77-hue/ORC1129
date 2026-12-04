# -*- coding: utf-8 -*-
"""Groq OCR 明細整理 → Telegram  +  AI 自由聊天(Streamlit 版)

部署:GitHub → Streamlit Community Cloud
金鑰只存在本次瀏覽連線的記憶體中;也可在 Cloud 的 Secrets 設定:
GROQ_API_KEY / TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID / OPENROUTER_API_KEY
"""
import base64
import io
import json
import os
import re
from datetime import datetime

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

OCR_PROMPT = """
你是收據、帳單、明細的 OCR 與整理助手。請辨識圖片中所有文字,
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
3. 「原文」依圖片由上到下逐行列出所有偵測到的文字。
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


# ------------------------------------------------------------------ OCR
def prepare_image(img_bytes: bytes, mime: str):
    if len(img_bytes) > MAX_RAW_BYTES or mime not in OK_MIMES:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img.thumbnail((2000, 2000))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        img_bytes, mime = buf.getvalue(), "image/jpeg"
    return base64.b64encode(img_bytes).decode("utf-8"), mime


def call_groq_ocr(client: Groq, model: str, b64: str, mime: str) -> str:
    base = dict(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": OCR_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }],
        temperature=0,
        max_completion_tokens=4096,
        top_p=1,
        stream=False,
    )
    try:  # qwen 系列:關閉思考模式
        resp = client.chat.completions.create(
            **base, reasoning_effort="none", reasoning_format="hidden")
    except Exception:  # 其他模型不支援這兩個參數時,退回一般呼叫
        resp = client.chat.completions.create(**base)
    return strip_think(resp.choices[0].message.content)


def parse_json(text: str):
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b <= a:
        return None
    try:
        return json.loads(text[a:b + 1])
    except json.JSONDecodeError:
        return None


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


def items_sum(d: dict):
    vals = [i["金額"] for i in d["明細"] if i["金額"] is not None]
    return sum(vals) if vals else None


def build_summary(results: dict) -> str:
    parts, grand, n = [], 0.0, 0
    for name, d in results.items():
        lines = [f"🧾 {name}"]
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
            lines.append("(未解析出明細)")
        s = items_sum(d)
        if s is not None:
            grand += s
            n += 1
            lines.append(f"🧮 明細加總:{fmt(s)}")
        if d["折扣或稅額"] is not None:
            lines.append(f"🏷️ 折扣/稅額:{fmt(d['折扣或稅額'])}")
        if d["總計"] is not None:
            lines.append(f"💰 單據總計:{fmt(d['總計'])}")
        parts.append("\n".join(lines))
    head = f"📊 共 {len(results)} 張圖片,明細加總合計:{fmt(grand)}"
    return head + "\n\n" + "\n\n".join(parts)


def build_xlsx(results: dict) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    wb = Workbook()
    ws = wb.active
    ws.title = "明細總表"
    hfont = Font(name="Microsoft JhengHei", bold=True, color="FFFFFF", size=11)
    hfill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    bfont = Font(name="Microsoft JhengHei", size=11)
    thin = Side(style="thin")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def header(sheet, cols):
        for c, h in enumerate(cols, 1):
            cell = sheet.cell(row=1, column=c, value=h)
            cell.font, cell.fill, cell.border = hfont, hfill, border
            cell.alignment = Alignment(horizontal="center", vertical="center")

    header(ws, ["圖片", "店家", "日期", "品項", "數量", "單價", "金額"])
    r = 2
    for name, d in results.items():
        for it in d["明細"]:
            row = [name, d["店家"], d["日期"], it["品項"], it["數量"], it["單價"], it["金額"]]
            for c, v in enumerate(row, 1):
                cell = ws.cell(row=r, column=c, value=v)
                cell.font, cell.border = bfont, border
                if c >= 5:
                    cell.number_format = "#,##0.##"
            r += 1
    if r > 2:
        ws.cell(row=r, column=6, value="合計").font = Font(name="Microsoft JhengHei", bold=True)
        tot = ws.cell(row=r, column=7, value=f"=SUM(G2:G{r - 1})")
        tot.font = Font(name="Microsoft JhengHei", bold=True)
        tot.number_format = "#,##0.##"
    for col, w in zip("ABCDEFG", [24, 18, 14, 30, 8, 12, 12]):
        ws.column_dimensions[col].width = w

    used = {"明細總表"}
    for name, d in results.items():
        base = re.sub(r"[\[\]:*?/\\]", "_", os.path.splitext(name)[0])[:31] or "sheet"
        sheet, n = base, 1
        while sheet in used:
            suf = f"_{n}"
            sheet = base[: 31 - len(suf)] + suf
            n += 1
        used.add(sheet)
        s = wb.create_sheet(title=sheet)
        header(s, ["行號", "原文"])
        for i, line in enumerate(d["原文"], 1):
            for c, v in enumerate([i, line], 1):
                cell = s.cell(row=i + 1, column=c, value=v)
                cell.font, cell.border = bfont, border
        s.column_dimensions["A"].width = 8
        s.column_dimensions["B"].width = 60

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ------------------------------------------------------------------ Telegram
def tg_call(token: str, method: str, **kw) -> dict:
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/{method}", timeout=60, **kw)
        return r.json()
    except Exception as e:
        return {"ok": False, "description": str(e)}


def tg_send_text(token: str, chat_id: str, text: str) -> dict:
    chunks, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > 4000:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        chunks.append(cur)
    last = {"ok": True}
    for c in chunks:
        last = tg_call(token, "sendMessage", data={"chat_id": chat_id, "text": c})
        if not last.get("ok"):
            break
    return last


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
st.set_page_config(page_title="Groq OCR 明細整理 → Telegram", page_icon="🧾", layout="wide")

for k, v in {"results": {}, "images": {}, "messages": []}.items():
    st.session_state.setdefault(k, v)

# ---- 側邊欄
with st.sidebar:
    st.header("⚙️ 設定")
    groq_key = st.text_input("Groq API Key", type="password",
                             placeholder="已由 Secrets 提供" if get_secret("GROQ_API_KEY") else "gsk_...",
                             help="https://console.groq.com/keys") or get_secret("GROQ_API_KEY")
    ocr_model = st.text_input("Groq 模型(OCR 需支援圖片)", value=OCR_DEFAULT_MODEL)
    st.divider()
    tg_token = st.text_input("Telegram Bot Token", type="password") or get_secret("TELEGRAM_BOT_TOKEN")
    tg_chat = st.text_input("Telegram Chat ID") or get_secret("TELEGRAM_CHAT_ID")
    if st.button("測試 Telegram 連線", use_container_width=True):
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
    st.divider()
    st.subheader("推送內容")
    send_text = st.checkbox("文字摘要(明細與金額)", value=True)
    send_img = st.checkbox("原圖", value=False)
    send_xlsx = st.checkbox("XLSX 檔案", value=True)
    st.caption("金鑰只存在本次瀏覽連線的記憶體中,不會寫入程式碼或 GitHub。")

st.title("🧾 Groq OCR 明細整理 → Telegram")
tab_ocr, tab_chat = st.tabs(["🧾 OCR 明細整理", "💬 AI 自由聊天"])

# ================================================================== OCR 分頁
with tab_ocr:
    uploaded = st.file_uploader("上傳圖片(可一次多選)",
                                type=["jpg", "jpeg", "png", "webp", "bmp"],
                                accept_multiple_files=True)
    if uploaded:
        with st.expander(f"已上傳 {len(uploaded)} 張圖片(預覽)"):
            cols = st.columns(min(len(uploaded), 5))
            for i, f in enumerate(uploaded):
                cols[i % len(cols)].image(f.getvalue(), caption=f.name, width=160)

    if st.button("① 開始辨識並整理", type="primary", disabled=not uploaded):
        if not groq_key:
            st.error("請先在側邊欄輸入 Groq API Key。")
        else:
            client = Groq(api_key=groq_key)
            results, images = {}, {}
            bar = st.progress(0.0, text="準備中...")
            for idx, f in enumerate(uploaded, 1):
                bar.progress((idx - 1) / len(uploaded), text=f"[{idx}/{len(uploaded)}] 辨識中:{f.name}")
                name, n = f.name, 2
                while name in results:
                    name = f"{os.path.splitext(f.name)[0]}_{n}{os.path.splitext(f.name)[1]}"
                    n += 1
                try:
                    raw_bytes = f.getvalue()
                    b64, mime = prepare_image(raw_bytes, f.type)
                    raw = call_groq_ocr(client, ocr_model, b64, mime)
                    results[name] = normalize(parse_json(raw), raw)
                    images[name] = raw_bytes
                except Exception as e:
                    st.error(f"❌ {f.name} 失敗:{e}")
            bar.progress(1.0, text="完成")
            st.session_state.results, st.session_state.images = results, images

    results = st.session_state.results
    if results:
        grand = sum(s for s in (items_sum(d) for d in results.values()) if s is not None)
        c1, c2 = st.columns(2)
        c1.metric("圖片數", len(results))
        c2.metric("明細加總合計", fmt(grand))

        for name, d in results.items():
            title = f"🧾 {name}" + (f"|{d['店家']}" if d["店家"] else "") + (f"|{d['日期']}" if d["日期"] else "")
            with st.expander(title, expanded=True):
                if d["明細"]:
                    st.dataframe(pd.DataFrame(d["明細"]), use_container_width=True, hide_index=True)
                else:
                    st.caption("未解析出明細")
                s = items_sum(d)
                st.write(f"🧮 明細加總:**{fmt(s)}**"
                         + (f"　💰 單據總計:**{fmt(d['總計'])}**" if d["總計"] is not None else "")
                         + (f"　🏷️ 折扣/稅額:**{fmt(d['折扣或稅額'])}**" if d["折扣或稅額"] is not None else ""))
                if d["原文"]:
                    with st.popover("查看原文逐行"):
                        st.text("\n".join(f"{i}, {l}" for i, l in enumerate(d["原文"], 1)))

        st.download_button(
            "💾 下載 XLSX", data=build_xlsx(results),
            file_name=f"ocr_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        st.divider()
        if st.button("② 推送到 Telegram"):
            if not tg_token or not tg_chat:
                st.error("請先在側邊欄填入 Telegram Bot Token 與 Chat ID。")
            elif not (send_text or send_img or send_xlsx):
                st.warning("請至少勾選一種推送內容。")
            else:
                with st.spinner("推送中..."):
                    logs = []
                    if send_text:
                        r = tg_send_text(tg_token, tg_chat, build_summary(results))
                        logs.append(("文字摘要", r))
                    if send_img:
                        for name, b in st.session_state.images.items():
                            r = tg_call(tg_token, "sendPhoto",
                                        data={"chat_id": tg_chat, "caption": name[:200]},
                                        files={"photo": (name, b)})
                            if not r.get("ok"):  # 圖片太大或格式不符時改用文件方式
                                r = tg_call(tg_token, "sendDocument",
                                            data={"chat_id": tg_chat, "caption": name[:200]},
                                            files={"document": (name, b)})
                            logs.append((f"原圖 {name}", r))
                    if send_xlsx:
                        fn = f"ocr_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
                        r = tg_call(tg_token, "sendDocument", data={"chat_id": tg_chat},
                                    files={"document": (fn, build_xlsx(results))})
                        logs.append(("XLSX 檔案", r))
                for label, r in logs:
                    if r.get("ok"):
                        st.success(f"✅ {label} 已送出")
                    else:
                        st.error(f"❌ {label} 失敗:{r.get('description')}")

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
        custom = st.text_input("或手動輸入模型 ID(留空則使用選單)")
        chat_model = custom.strip() or picked
        temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)
        sys_prompt = st.text_area("系統提示詞", value="你是一位樂於助人的助理,請用繁體中文回答。")
        use_ocr_ctx = st.checkbox("把最近一次 OCR 明細帶入對話", value=False,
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
                        system += "\n\n以下是使用者最近一次 OCR 整理的明細,可供參考:\n" + build_summary(st.session_state.results)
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
