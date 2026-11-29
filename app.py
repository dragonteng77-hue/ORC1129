# -*- coding: utf-8 -*-
"""Groq OCR → XLSX 工具(Streamlit 版)

部署:GitHub → Streamlit Community Cloud
API Key 可在側邊欄輸入,或在 Cloud 的 Secrets 設定 GROQ_API_KEY。
"""
import base64
import io
import os
import re
from datetime import datetime

import pandas as pd
import streamlit as st
from groq import Groq
from PIL import Image

DEFAULT_MODEL = "qwen/qwen3.8-27b"
PROMPT = """
請對圖片內容進行 OCR,將偵測到的所有文字以【逐行】的方式輸出。
每一行請用以下格式:
行號, 內容
例如:
1, 這是第一行文字
2, 這是第二行文字
請務必嚴格遵守此格式,不要多加說明,也不要輸出任何思考過程或分析,
只回傳最終逐行結果。
"""
MAX_RAW_BYTES = 3 * 1024 * 1024  # 超過就先縮圖(Groq base64 圖片上限約 4MB)


# ---------------------------------------------------------------- 工具函數
def prepare_image(img_bytes: bytes, mime: str) -> tuple[str, str]:
    """回傳 (base64, mime);太大的圖會先縮小成 JPEG。"""
    if len(img_bytes) > MAX_RAW_BYTES:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img.thumbnail((2000, 2000))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        img_bytes, mime = buf.getvalue(), "image/jpeg"
    return base64.b64encode(img_bytes).decode("utf-8"), mime or "image/jpeg"


def strip_think(text: str) -> str:
    """移除思考型模型回傳內容中的 <think>...</think> 區塊"""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>")[0]
    return cleaned.strip()


def call_groq_ocr(client: Groq, model: str, b64: str, mime: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }],
        temperature=0,
        max_completion_tokens=2048,
        top_p=1,
        stream=False,
        reasoning_effort="none",
        reasoning_format="hidden",
    )
    return strip_think(resp.choices[0].message.content)


def parse_ocr_to_rows(text: str) -> list[dict]:
    rows = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(\d+)\s*[,、,]\s*(.+)$", line)
        if m:
            rows.append({"行號": m.group(1), "內容": m.group(2)})
        else:
            rows.append({"行號": str(len(rows) + 1), "內容": line})
    return rows


def build_xlsx(ocr_dict: dict) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    wb = Workbook()
    wb.remove(wb.active)

    header_font = Font(name="Microsoft JhengHei", bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_align = Alignment(horizontal="center", vertical="center")
    body_font = Font(name="Microsoft JhengHei", size=11)
    thin = Side(style="thin")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    used = set()
    for img_name, rows in ocr_dict.items():
        base = re.sub(r"[\[\]:*?/\\]", "_", os.path.splitext(img_name)[0])[:31] or "sheet"
        name, n = base, 1
        while name in used:
            suffix = f"_{n}"
            name = base[: 31 - len(suffix)] + suffix
            n += 1
        used.add(name)

        ws = wb.create_sheet(title=name)
        for c, h in enumerate(["行號", "內容"], start=1):
            cell = ws.cell(row=1, column=c, value=h)
            cell.font, cell.fill = header_font, header_fill
            cell.alignment, cell.border = header_align, border
        for r_idx, r in enumerate(rows, start=2):
            for c, key in enumerate(["行號", "內容"], start=1):
                cell = ws.cell(row=r_idx, column=c, value=r[key])
                cell.font, cell.border = body_font, border
        ws.column_dimensions["A"].width = 8
        ws.column_dimensions["B"].width = 50

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def get_secret_key() -> str:
    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return ""


# ---------------------------------------------------------------- 介面
st.set_page_config(page_title="Groq OCR → XLSX", page_icon="🖼️", layout="wide")
st.title("🖼️ Groq OCR → XLSX 工具")
st.caption("上傳多張圖片,逐張呼叫 Groq API 辨識文字,並匯出成 xlsx(每張圖一個工作表)")

if "ocr_dict" not in st.session_state:
    st.session_state.ocr_dict = {}

with st.sidebar:
    st.header("⚙️ 設定")
    secret_key = get_secret_key()
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value="",
        placeholder="已由 Secrets 提供" if secret_key else "gsk_...",
        help="可到 https://console.groq.com/keys 建立。金鑰只存在本次連線,不會寫入檔案。",
    ) or secret_key
    model = st.text_input("模型", value=DEFAULT_MODEL)
    st.info("⚠️ 請勿把 API Key 寫進程式碼或上傳到 GitHub。")

uploaded = st.file_uploader(
    "📂 選擇要 OCR 的圖片(可多選)",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
)

if uploaded:
    with st.expander(f"已上傳 {len(uploaded)} 張圖片(預覽)", expanded=False):
        cols = st.columns(min(len(uploaded), 5))
        for i, f in enumerate(uploaded):
            cols[i % len(cols)].image(f.getvalue(), caption=f.name, width=160)

run = st.button("🚀 開始 OCR", type="primary", disabled=not uploaded)

if run:
    if not api_key:
        st.error("請先在側邊欄輸入 Groq API Key。")
    else:
        client = Groq(api_key=api_key)
        results = {}
        progress = st.progress(0.0, text="準備中...")
        total = len(uploaded)
        for idx, f in enumerate(uploaded, start=1):
            progress.progress((idx - 1) / total, text=f"[{idx}/{total}] 處理中:{f.name}")
            try:
                b64, mime = prepare_image(f.getvalue(), f.type)
                text = call_groq_ocr(client, model, b64, mime)
                results[f.name] = parse_ocr_to_rows(text)
            except Exception as e:
                st.error(f"❌ {f.name} 呼叫失敗:{e}")
        progress.progress(1.0, text="完成")
        st.session_state.ocr_dict = results

ocr_dict = st.session_state.ocr_dict
if ocr_dict:
    total_lines = sum(len(v) for v in ocr_dict.values())
    if total_lines:
        st.success(f"🎉 共從 {len(ocr_dict)} 張圖片解析出 {total_lines} 行文字")
    else:
        st.warning("⚠️ 所有圖片均未偵測到任何文字")

    for name, rows in ocr_dict.items():
        with st.expander(f"📝 {name}({len(rows)} 行)", expanded=True):
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.caption("此圖未偵測到任何文字")

    if total_lines:
        fname = f"ocr_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        st.download_button(
            "💾 下載 XLSX",
            data=build_xlsx(ocr_dict),
            file_name=fname,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
