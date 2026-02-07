import os
import json
import calendar
from datetime import date
from io import BytesIO
from pathlib import Path
import re

import pandas as pd
import streamlit as st
import requests

from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

from st_aggrid import AgGrid, GridOptionsBuilder, GridUpdateMode, JsCode, DataReturnMode

try:
    import holidays
except Exception:
    holidays = None


# ----------------------------
# Constantes
# ----------------------------
MESES_PT = {
    1: "Janeiro", 2: "Fevereiro", 3: "Março", 4: "Abril", 5: "Maio", 6: "Junho",
    7: "Julho", 8: "Agosto", 9: "Setembro", 10: "Outubro", 11: "Novembro", 12: "Dezembro"
}
DIAS_SEMANA_PT = ["SEG", "TER", "QUA", "QUI", "SEX", "SÁB", "DOM"]  # weekday(): 0..6

# Status possíveis na escala
STATUS_VALUES = ["T", "F", "X", "A", "B", "V"]
STATUS_LABELS = {
    "T": "Trabalhando",
    "F": "Folga",
    "X": "Fechado",
    "A": "Atestado",
    "B": "Banco de horas",
    "V": "Férias",
}

APP_DIR = Path(__file__).resolve().parent
SHIFTS_JSON = APP_DIR / "shifts.json"
EMPLOYEES_JSON = APP_DIR / "employees.json"
RULES_JSON = APP_DIR / "rules.json"

# ----------------------------
# Feriados 2026 (base ANBIMA)
# ----------------------------
FERIADOS_2026_BR = {
    "2026-01-01": "Confraternização Universal",
    "2026-02-16": "Carnaval",
    "2026-02-17": "Carnaval",
    "2026-04-03": "Paixão de Cristo",
    "2026-04-21": "Tiradentes",
    "2026-05-01": "Dia do Trabalho",
    "2026-06-04": "Corpus Christi",
    "2026-09-07": "Independência do Brasil",
    "2026-10-12": "Nossa Sra.ª Aparecida - Padroeira do Brasil",
    "2026-11-02": "Finados",
    "2026-11-15": "Proclamação da República",
    "2026-11-20": "Dia Nacional de Zumbi e da Consciência Negra",
    "2026-12-25": "Natal",
}

# Modelos comuns na Groq (OpenAI-compatible)
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "llama3-70b-8192",
    "llama3-8b-8192",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]


# ----------------------------
# JSON helpers
# ----------------------------
def load_json(path: Path, default):
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return default


def save_json(path: Path, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def persist_turnos_and_employees(turnos: dict):
    save_json(SHIFTS_JSON, {"turnos": turnos})
    employees = []
    for turno, pessoas in turnos.items():
        for p in pessoas:
            employees.append({"name": p, "turno": turno})
    save_json(EMPLOYEES_JSON, {"employees": employees})


# Regras agora guardam texto + sugestão
def load_rules() -> list:
    data = load_json(RULES_JSON, {})
    if not isinstance(data, dict):
        return []
    if "rules" in data and isinstance(data["rules"], list):
        out = []
        for r in data["rules"]:
            if isinstance(r, dict) and isinstance(r.get("text"), str):
                out.append({"text": r["text"], "suggestion": str(r.get("suggestion", "") or "")})
        return out

    tags = data.get("tags", [])
    if isinstance(tags, list):
        return [{"text": str(t), "suggestion": ""} for t in tags if str(t).strip()]

    return []


def persist_rules(rules: list):
    clean = []
    for r in rules or []:
        if isinstance(r, dict):
            txt = str(r.get("text", "")).strip()
            if txt:
                clean.append({"text": txt, "suggestion": str(r.get("suggestion", "") or "")})
    save_json(RULES_JSON, {"rules": clean})


def export_database_bundle(turnos: dict, rules: list) -> dict:
    """
    Exporta um "banco" portátil.
    Inclui:
      - turnos (mapa turno -> [colaboradores])
      - employees (lista com name/turno)
      - rules (texto + sugestão)
    """
    employees = []
    for turno, pessoas in (turnos or {}).items():
        for p in pessoas or []:
            if str(p).strip():
                employees.append({"name": str(p).strip(), "turno": str(turno)})

    return {
        "version": 1,
        "turnos": turnos or {},
        "employees": employees,
        "rules": [
            {"text": str(r.get("text", "")).strip(), "suggestion": str(r.get("suggestion", "") or "")}
            for r in (rules or [])
            if isinstance(r, dict) and str(r.get("text", "")).strip()
        ],
    }


def import_database_bundle(obj: dict):
    """
    Importa o bundle e grava nos JSONs locais.
    Retorna (turnos, rules) para atualizar session_state.
    """
    if not isinstance(obj, dict):
        raise ValueError("Arquivo inválido: JSON raiz não é um objeto.")

    turnos = obj.get("turnos")
    rules = obj.get("rules")
    employees = obj.get("employees")

    if not isinstance(turnos, dict):
        raise ValueError("Arquivo inválido: campo 'turnos' ausente ou inválido.")
    if rules is not None and not isinstance(rules, list):
        raise ValueError("Arquivo inválido: campo 'rules' inválido.")
    if employees is not None and not isinstance(employees, list):
        raise ValueError("Arquivo inválido: campo 'employees' inválido.")

    # normaliza turnos
    norm_turnos = {}
    for tname, pessoas in turnos.items():
        tname_s = str(tname).strip()
        if not tname_s:
            continue
        if not isinstance(pessoas, list):
            pessoas = []
        norm_pessoas = []
        for p in pessoas:
            ps = str(p).strip()
            if ps:
                norm_pessoas.append(ps)
        # remove duplicatas preservando ordem
        seen = set()
        uniq = []
        for p in norm_pessoas:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        norm_turnos[tname_s] = uniq

    # normaliza rules
    norm_rules = []
    if isinstance(rules, list):
        for r in rules:
            if isinstance(r, dict):
                txt = str(r.get("text", "")).strip()
                if not txt:
                    continue
                sug = str(r.get("suggestion", "") or "")
                norm_rules.append({"text": txt, "suggestion": sug})

    # grava arquivos
    save_json(SHIFTS_JSON, {"turnos": norm_turnos})
    # employees.json sempre recalculado a partir de turnos (mais confiável)
    persist_turnos_and_employees(norm_turnos)
    persist_rules(norm_rules)

    return norm_turnos, norm_rules


# ----------------------------
# Data helpers
# ----------------------------
def month_days(year: int, month: int):
    last_day = calendar.monthrange(year, month)[1]
    return [date(year, month, d) for d in range(1, last_day + 1)]


def prev_month_year(year: int, month: int):
    if month == 1:
        return year - 1, 12
    return year, month - 1


def days_by_weekday_map(year: int, month: int):
    days = month_days(year, month)
    out = {k: [] for k in DIAS_SEMANA_PT}
    for d in days:
        out[DIAS_SEMANA_PT[d.weekday()]].append(d.day)
    return out


def get_holidays_for_month(year: int, month: int):
    out = []

    if year == 2026:
        for iso, name in FERIADOS_2026_BR.items():
            d = date.fromisoformat(iso)
            if d.month == month:
                out.append((d, name))
        out.sort(key=lambda x: x[0])
        return out

    if holidays is None:
        return []

    try:
        br_holidays = holidays.country_holidays("BR", years=[year])
        for day, name in br_holidays.items():
            if isinstance(day, date) and day.year == year and day.month == month:
                out.append((day, str(name)))
        out.sort(key=lambda x: x[0])
        return out
    except Exception:
        return []


# ----------------------------
# Schedule DF
# ----------------------------
def build_schedule_df(year: int, month: int, turnos: dict):
    days = month_days(year, month)
    day_cols = [d.strftime("%d") for d in days]

    rows = []
    for turno, pessoas in turnos.items():
        header_row = {"Turno": turno, "Colaborador": "", "_tipo": "TURN_HEADER"}
        for c in day_cols:
            header_row[c] = ""
        rows.append(header_row)

        for p in pessoas:
            row = {"Turno": turno, "Colaborador": p, "_tipo": "NORMAL"}
            for c in day_cols:
                row[c] = "T"
            rows.append(row)

    df = pd.DataFrame(rows)

    weekday_row = {"Turno": "", "Colaborador": "DIA", "_tipo": "WEEKDAY"}
    for d in days:
        weekday_row[d.strftime("%d")] = DIAS_SEMANA_PT[d.weekday()]

    return df, weekday_row, day_cols


def ensure_month_shape(df: pd.DataFrame, year: int, month: int, turnos: dict):
    new_df, new_weekday_row, day_cols = build_schedule_df(year, month, turnos)

    if df is None or df.empty:
        return new_df, new_weekday_row, day_cols

    base_cols = ["Turno", "Colaborador", "_tipo"]
    for c in base_cols:
        if c not in df.columns:
            df[c] = ""

    for c in day_cols:
        if c not in df.columns:
            df[c] = pd.NA

    keep_cols = base_cols + day_cols
    df = df[[c for c in df.columns if c in keep_cols]]

    for c in day_cols:
        mask_normal = (df["_tipo"] == "NORMAL")
        mask_header = (df["_tipo"] == "TURN_HEADER")
        mask_weekday = (df["_tipo"] == "WEEKDAY")

        empty_normal = df[c].isna() | (df[c].astype(str).str.strip() == "") | (df[c].astype(str).str.lower() == "none")
        df.loc[mask_normal & empty_normal, c] = "T"

        empty_header = df[c].isna() | (df[c].astype(str).str.lower() == "none")
        df.loc[mask_header & empty_header, c] = ""

        if mask_weekday.any():
            df.loc[mask_weekday, c] = new_weekday_row[c]

        invalid_normal = mask_normal & ~df[c].isin(STATUS_VALUES)
        df.loc[invalid_normal, c] = "T"

    df = df[base_cols + day_cols]
    return df, new_weekday_row, day_cols


# ----------------------------
# PDF
# ----------------------------
def make_pdf(schedule_df: pd.DataFrame, weekday_row: dict, year: int, month: int, tags: list, feriados: list):
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        leftMargin=18,
        rightMargin=18,
        topMargin=18,
        bottomMargin=18
    )

    styles = getSampleStyleSheet()
    story = []

    titulo = f"Escala 6x1 - {MESES_PT.get(month, str(month))}/{year}"
    story.append(Paragraph(titulo, styles["Title"]))
    story.append(Spacer(1, 8))

    if schedule_df is None or schedule_df.empty:
        story.append(Paragraph("Sem dados (adicione turnos e colaboradores).", styles["Normal"]))
        doc.build(story)
        buffer.seek(0)
        return buffer

    day_cols = [c for c in schedule_df.columns if c.isdigit()]
    header = ["Colaborador"] + day_cols
    data = [header]

    for _, r in schedule_df.iterrows():
        if r.get("_tipo") == "TURN_HEADER":
            data.append([r["Turno"]] + [""] * len(day_cols))
        else:
            data.append([r["Colaborador"]] + [r[c] for c in day_cols])

    data.append(["DIA"] # linha final
                + [weekday_row.get(c, "") for c in day_cols])

    page_w, _ = landscape(A4)
    usable_w = page_w - doc.leftMargin - doc.rightMargin

    n_days = len(day_cols)
    colab_w = 130
    remaining = max(usable_w - colab_w, 50)
    day_w = remaining / max(n_days, 1)
    col_widths = [colab_w] + [day_w] * n_days

    table = Table(data, colWidths=col_widths, repeatRows=1)

    base_style = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),

        ("BACKGROUND", (0, 0), (-1, 0), colors.white),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),

        ("ALIGN", (0, 1), (0, -1), "LEFT"),
    ]

    for r in range(1, len(data) - 1):
        is_turn_header = (data[r][0] != "" and data[r][1:] == [""] * n_days and data[r][0] != "DIA")
        if is_turn_header:
            base_style.append(("SPAN", (1, r), (n_days, r)))
            base_style.append(("BACKGROUND", (0, r), (n_days, r), colors.whitesmoke))
            base_style.append(("FONTNAME", (0, r), (n_days, r), "Helvetica-Bold"))
            base_style.append(("ALIGN", (0, r), (n_days, r), "LEFT"))
        else:
            for c in range(1, 1 + n_days):
                val = data[r][c]
                if val == "T":
                    base_style.append(("BACKGROUND", (c, r), (c, r), colors.lightgreen))
                elif val == "F":
                    base_style.append(("BACKGROUND", (c, r), (c, r), colors.lightblue))
                elif val == "X":
                    base_style.append(("BACKGROUND", (c, r), (c, r), colors.lightgrey))
                elif val == "A":
                    base_style.append(("BACKGROUND", (c, r), (c, r), colors.pink))
                elif val == "B":
                    base_style.append(("BACKGROUND", (c, r), (c, r), colors.lightgoldenrodyellow))
                elif val == "V":
                    base_style.append(("BACKGROUND", (c, r), (c, r), colors.lavender))

    last_r = len(data) - 1
    base_style += [
        ("BACKGROUND", (0, last_r), (-1, last_r), colors.white),
        ("FONTNAME", (0, last_r), (-1, last_r), "Helvetica-Bold"),
        ("FONTSIZE", (0, last_r), (-1, last_r), 7),
    ]

    table.setStyle(TableStyle(base_style))
    story.append(table)
    story.append(Spacer(1, 10))

    legend_html = (
        "<b>Legenda:</b><br/>"
        "• T = Trabalhando<br/>"
        "• F = Folga<br/>"
        "• X = Fechado<br/>"
        "• A = Atestado<br/>"
        "• B = Banco de horas<br/>"
        "• V = Férias"
    )
    story.append(Paragraph(legend_html, styles["Normal"]))
    story.append(Spacer(1, 8))

    if tags:
        restr_html = "<b>Restrições:</b><br/>" + "<br/>".join([f"• {t}" for t in tags])
        story.append(Paragraph(restr_html, styles["Normal"]))
        story.append(Spacer(1, 6))
    else:
        story.append(Paragraph("<b>Restrições:</b> (nenhuma)", styles["Normal"]))
        story.append(Spacer(1, 6))

    if feriados:
        fer_html = "<b>Feriados do mês:</b><br/>" + "<br/>".join(
            [f"• {d.strftime('%d/%m')}: {name}" for d, name in feriados]
        )
        story.append(Paragraph(fer_html, styles["Normal"]))
    else:
        story.append(Paragraph("<b>Feriados do mês:</b> (não informado)", styles["Normal"]))

    doc.build(story)
    buffer.seek(0)
    return buffer


# ----------------------------
# Groq (LLM)
# ----------------------------
def groq_chat(api_key: str, model: str, messages: list, max_tokens: int = 300, temperature: float = 0.2) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "temperature": temperature, "max_tokens": max_tokens, "messages": messages}

    r = requests.post(url, headers=headers, json=payload, timeout=45)

    if not r.ok:
        try:
            err = r.json()
        except Exception:
            err = r.text
        raise RuntimeError(f"Groq API erro {r.status_code}: {err}")

    data = r.json()
    return (data["choices"][0]["message"]["content"] or "").strip()


def groq_suggest_short(prompt: str, api_key: str, model: str) -> str:
    return groq_chat(
        api_key=api_key,
        model=model,
        max_tokens=160,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "Você é um assistente de escala 6x1. Responda em PT-BR com uma sugestão curta (1–3 linhas). "
                    "Objetivo: transformar a consideração em ação prática. "
                    "Use SOMENTE o contexto fornecido. "
                    "Se estiver ambígua, faça 1 pergunta curta."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    )


def groq_test_minimal(api_key: str, model: str) -> str:
    return groq_chat(
        api_key=api_key,
        model=model,
        max_tokens=20,
        temperature=0.0,
        messages=[{"role": "user", "content": "Responda apenas: OK"}],
    )


def normalize_text(s: str) -> str:
    return " ".join((s or "").strip().lower().split())


def extract_json_object(text: str):
    if not text:
        return None
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            return json.loads(text)
        except Exception:
            pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def build_llm_context(year_i: int, month_i: int, prev_tags: list) -> str:
    feriados_mes = get_holidays_for_month(year_i, month_i)
    dias_mes_atual = calendar.monthrange(year_i, month_i)[1]
    y_prev, m_prev = prev_month_year(year_i, month_i)
    dias_mes_passado = calendar.monthrange(y_prev, m_prev)[1]

    folgas_prev = dias_mes_passado / 7
    folgas_atual = dias_mes_atual / 7

    folgas_prev_txt = f"{folgas_prev:.2f}".replace(".", ",")
    folgas_atual_txt = f"{folgas_atual:.2f}".replace(".", ",")

    mapa = days_by_weekday_map(year_i, month_i)

    fer_str = "(não informado)"
    if feriados_mes:
        fer_str = " | ".join([f"{d.strftime('%d/%m/%Y')}: {name}" for d, name in feriados_mes])

    mapa_str = "\n".join([f"{k}: {', '.join(str(n) for n in mapa[k])}" for k in DIAS_SEMANA_PT])

    shifts = load_json(SHIFTS_JSON, {"turnos": {}})
    employees = load_json(EMPLOYEES_JSON, {"employees": []})

    turnos_map = shifts.get("turnos") or {}
    employees_list = employees.get("employees") or []

    ctx = f"""
MÊS/ANO: {MESES_PT.get(month_i, str(month_i))}/{year_i}
FERIADOS DO MÊS: {fer_str}

MÊS PASSADO: ({dias_mes_passado}/7) = {folgas_prev_txt} folgas (referência)
MÊS ATUAL: ({dias_mes_atual}/7) = {folgas_atual_txt} folgas por colaborador (referência)

DIAS DO MÊS POR DIA DA SEMANA:
{mapa_str}

TURNOS (mapa): {json.dumps(turnos_map, ensure_ascii=False)}
COLABORADORES (lista): {json.dumps(employees_list, ensure_ascii=False)}

CONSIDERAÇÕES JÁ REGISTRADAS:
- """ + ("\n- ".join(prev_tags) if prev_tags else "(nenhuma)") + "\n"
    return ctx.strip()


def should_enforce_same_shift_not_same_day(tags: list) -> bool:
    joined = " \n ".join([normalize_text(t) for t in (tags or [])])
    if "mesmo turno" in joined and "mesmo dia" in joined and ("nao pode" in joined or "não pode" in joined or "ninguem" in joined or "ninguém" in joined):
        return True
    return False


def apply_plan_to_schedule_df(schedule_df: pd.DataFrame, plan: dict, year_i: int, month_i: int, turnos: dict, enforce_shift_unique: bool):
    """
    Aplica apenas F (folga) conforme o plano.
    Preserva X/A/B/V já marcados manualmente (não sobrescreve).
    """
    if schedule_df is None or schedule_df.empty:
        return schedule_df

    day_cols = [c for c in schedule_df.columns if c.isdigit()]
    days_int = [int(c) for c in day_cols]
    max_day = max(days_int) if days_int else 0

    employee_days_off = (plan or {}).get("employee_days_off") or {}
    if not isinstance(employee_days_off, dict):
        return schedule_df

    emp_to_turno = {}
    for turno, pessoas in (turnos or {}).items():
        for p in pessoas:
            emp_to_turno[p] = turno

    # Reset controlado: apenas T/F/vazio -> T ; preserva X/A/B/V
    for idx, row in schedule_df.iterrows():
        if row.get("_tipo") == "NORMAL":
            for c in day_cols:
                cur = str(schedule_df.at[idx, c] or "").strip().upper()
                if cur not in ["X", "A", "B", "V"]:
                    schedule_df.at[idx, c] = "T"

    # aplica folgas (sem sobrescrever X/A/B/V)
    for idx, row in schedule_df.iterrows():
        if row.get("_tipo") != "NORMAL":
            continue
        emp = row.get("Colaborador", "")
        raw = employee_days_off.get(emp)
        if raw is None:
            continue

        norm_days = []
        if isinstance(raw, list):
            for d in raw:
                try:
                    if isinstance(d, str) and d.strip().isdigit():
                        di = int(d.strip())
                    elif isinstance(d, int):
                        di = d
                    else:
                        continue
                    if 1 <= di <= max_day:
                        norm_days.append(di)
                except Exception:
                    continue

        for di in sorted(set(norm_days)):
            col = f"{di:02d}"
            if col in day_cols:
                cur = str(schedule_df.at[idx, col] or "").strip().upper()
                if cur in ["X", "A", "B", "V"]:
                    continue
                schedule_df.at[idx, col] = "F"

    if not enforce_shift_unique:
        return schedule_df

    # Ajuste: mesmo turno não folga no mesmo dia (apenas sobre F)
    turno_to_rows = {}
    for idx, row in schedule_df.iterrows():
        if row.get("_tipo") == "NORMAL":
            emp = row.get("Colaborador", "")
            turno = emp_to_turno.get(emp, row.get("Turno", ""))
            turno_to_rows.setdefault(turno, []).append(idx)

    for turno, idxs in turno_to_rows.items():
        if not idxs:
            continue

        for di in range(1, max_day + 1):
            col = f"{di:02d}"
            off_idxs = [ix for ix in idxs if schedule_df.at[ix, col] == "F"]
            if len(off_idxs) <= 1:
                continue

            for ix in off_idxs[1:]:
                moved = False
                for step in range(1, max_day + 1):
                    ndi = di + step
                    if ndi > max_day:
                        break
                    ncol = f"{ndi:02d}"
                    if any(schedule_df.at[other_ix, ncol] == "F" for other_ix in idxs):
                        continue
                    if str(schedule_df.at[ix, ncol] or "").strip().upper() == "T":
                        schedule_df.at[ix, col] = "T"
                        schedule_df.at[ix, ncol] = "F"
                        moved = True
                        break
                if not moved:
                    schedule_df.at[ix, col] = "T"

    return schedule_df


def groq_generate_schedule_plan(api_key: str, model: str, year_i: int, month_i: int, turnos: dict, tags: list) -> dict:
    dias_mes_atual = calendar.monthrange(year_i, month_i)[1]
    folgas_alvo = dias_mes_atual / 7
    folgas_alvo_int = max(1, int(round(folgas_alvo)))

    ctx = build_llm_context(year_i, month_i, tags)

    user_prompt = f"""
{ctx}

TAREFA:
Você deve gerar um ESBOÇO de escala do mês marcando folgas (F) por colaborador.
- Cada colaborador deve ter aproximadamente {folgas_alvo_int} folgas no mês.
- Use o mapa "DIAS DO MÊS POR DIA DA SEMANA" para entender quais datas são DOM, TER etc.
- Considere TODAS as considerações e evite contradições.
- Se existir regra de "mesmo turno não folga no mesmo dia", respeite.

OBS:
- Existem outros status (X,A,B,V), mas NESTE PLANO devolva SOMENTE dias de folga (F).

FORMATO DE SAÍDA (JSON PURO, sem texto extra):
{{
  "employee_days_off": {{
    "NOME_EXATO_DO_COLABORADOR": [1, 8, 15]
  }},
  "notes": "curto (opcional)"
}}

REGRAS:
- Só use dias válidos (1..{dias_mes_atual})
- NÃO invente colaboradores
- Não repita dias
""".strip()

    resp = groq_chat(
        api_key=api_key,
        model=model,
        max_tokens=900,
        temperature=0.15,
        messages=[
            {"role": "system", "content": "Responda APENAS com JSON válido conforme o schema pedido. Sem markdown."},
            {"role": "user", "content": user_prompt},
        ],
    )

    plan = extract_json_object(resp)
    if not plan:
        raise RuntimeError(f"Não consegui parsear JSON da IA. Resposta: {resp[:400]}")

    return plan


# ----------------------------
# Helpers UI
# ----------------------------
def render_aggrid(df: pd.DataFrame, weekday_row: dict, key_prefix: str):
    day_cols = [c for c in df.columns if c.isdigit()]
    first_day = day_cols[0] if day_cols else None
    n_days = len(day_cols)

    cell_style_all = JsCode("""
    function(params) {
        if (params.data && params.data._tipo === 'WEEKDAY') {
            return { fontSize: '12px', fontWeight: '900', textAlign: 'center', backgroundColor: '#ffffff' };
        }
        if (params.data && params.data._tipo === 'TURN_HEADER') {
            return { backgroundColor: '#f2f2f2', fontWeight: '900', textAlign: 'left', paddingLeft: '10px' };
        }

        if (params.value === 'T') return { backgroundColor: '#22c55e', color:'#0b0f14', fontWeight: '900', textAlign: 'center' }; // verde forte
        if (params.value === 'F') return { backgroundColor: '#3b82f6', color:'#ffffff', fontWeight: '900', textAlign: 'center' }; // azul forte
        if (params.value === 'X') return { backgroundColor: '#64748b', color:'#ffffff', fontWeight: '900', textAlign: 'center' }; // cinza/ardósia
        if (params.value === 'V') return { backgroundColor: '#ef4444', color:'#ffffff', fontWeight: '900', textAlign: 'center' }; // vermelho forte
        if (params.value === 'B') return { backgroundColor: '#f59e0b', color:'#0b0f14', fontWeight: '900', textAlign: 'center' }; // laranja forte
        if (params.value === 'A') return { backgroundColor: '#a855f7', color:'#ffffff', fontWeight: '900', textAlign: 'center' }; // roxo forte


        return { textAlign: 'center' };
    }
    """)

    # Clique cicla status: T → F → A → B → V → X → T
    on_cell_clicked = JsCode("""
    function(e) {
        const colId = e.column.getId();
        const isDay = /^[0-9]{2}$/.test(colId);
        const isHeader = (e.data && e.data._tipo === 'TURN_HEADER');
        const isDiaRow = (e.data && e.data._tipo === 'WEEKDAY');
        if (!isDay || isHeader || isDiaRow) return;

        const order = ['T', 'F', 'A', 'B', 'V', 'X'];
        const current = (e.node.data[colId] || 'T').toString().toUpperCase();
        const idx = order.indexOf(current);
        const next = order[(idx + 1) % order.length];

        e.node.setDataValue(colId, next);
    }
    """)

    #  tecla altera célula selecionada/focada
    # - pega a célula focada
    # - se tecla for T/F/X/A/B/V, altera o valor
    # - ignora cabeçalho de turno e linha DIA
    on_cell_key_down = JsCode("""
    function(e) {
        // e.event é o KeyboardEvent
        if (!e || !e.event) return;

        const key = (e.event.key || '').toString().toUpperCase();

        // só reage a teclas de 1 caractere que sejam status válidos
        const allowed = ['T','F','X','A','B','V'];
        if (key.length !== 1 || allowed.indexOf(key) === -1) return;

        // célula focada
        const focused = e.api.getFocusedCell();
        if (!focused) return;

        const rowIndex = focused.rowIndex;
        const colId = focused.column.getColId();

        const isDay = /^[0-9]{2}$/.test(colId);
        if (!isDay) return;

        const rowNode = e.api.getDisplayedRowAtIndex(rowIndex);
        if (!rowNode || !rowNode.data) return;

        const isHeader = (rowNode.data._tipo === 'TURN_HEADER');
        const isDiaRow = (rowNode.data._tipo === 'WEEKDAY');
        if (isHeader || isDiaRow) return;

        // aplica
        rowNode.setDataValue(colId, key);

        // evita rolagem/atalhos padrão quando pressionar espaço etc.
        e.event.preventDefault();
        e.event.stopPropagation();
    }
    """)

    gb = GridOptionsBuilder.from_dataframe(df)
    gb.configure_column("_tipo", hide=True)
    gb.configure_column("Turno", hide=True)
    gb.configure_column("Colaborador", pinned="left", width=200, minWidth=140)

    for c in day_cols:
        gb.configure_column(
            c,
            width=70,
            minWidth=66,
            editable=False,
            cellStyle=cell_style_all,
        )

    rows_count = len(df) + 1
    row_h = 34
    header_h = 34
    pinned_h = 34
    extra = 28
    grid_h = header_h + rows_count * row_h + pinned_h + extra
    grid_h = max(220, min(520, grid_h))

    gb.configure_grid_options(
        onCellClicked=on_cell_clicked,
        onCellKeyDown=on_cell_key_down,  # ✅ aqui
        suppressRowClickSelection=True,
        rowSelection="single",
        domLayout="normal",
        rowHeight=row_h,
        headerHeight=header_h,
        suppressColumnVirtualisation=True,
    )

    grid_options = gb.build()
    grid_options["defaultColDef"] = {"resizable": True}
    grid_options["pinnedBottomRowData"] = [weekday_row]

    if first_day is not None and n_days > 0:
        colspan_js = JsCode(f"""
        function(params) {{
          if (params.data && params.data._tipo === "TURN_HEADER") {{
            return {n_days};
          }}
          return 1;
        }}
        """)

        turno_text_js = JsCode("""
        function(params) {
          if (params.data && params.data._tipo === "TURN_HEADER") {
            return params.data.Turno;
          }
          return params.value;
        }
        """)

        hide_if_header_js = JsCode("""
        function(params) {
          if (params.data && params.data._tipo === "TURN_HEADER") return "";
          return params.data[params.colDef.field];
        }
        """)

        for col in grid_options["columnDefs"]:
            if col.get("field") == first_day:
                col["colSpan"] = colspan_js
                col["cellRenderer"] = turno_text_js
                col["cellStyle"] = cell_style_all

        for col in grid_options["columnDefs"]:
            if col.get("field") in day_cols and col.get("field") != first_day:
                col["valueGetter"] = hide_if_header_js
                col["cellStyle"] = cell_style_all

    grid_response = AgGrid(
        df,
        gridOptions=grid_options,
        update_mode=GridUpdateMode.MODEL_CHANGED,
        data_return_mode=DataReturnMode.AS_INPUT,
        reload_data=False,
        allow_unsafe_jscode=True,
        fit_columns_on_grid_load=False,
        height=grid_h,
        theme="alpine",
        key=f"{key_prefix}_grid",
    )

    updated = pd.DataFrame(grid_response["data"])
    return updated


# ----------------------------
# Streamlit App
# ----------------------------
st.set_page_config(page_title="Escala 6x1", layout="wide")
st.title("Sistema de Folga de Escala 6x1")

st.markdown("""
<style>
.ag-theme-alpine .ag-cell-value,
.ag-theme-alpine .ag-cell,
.ag-theme-alpine .ag-group-value,
.ag-theme-alpine .ag-group-child-count {
  overflow: visible !important;
  text-overflow: clip !important;
  white-space: nowrap !important;
}
.ag-theme-alpine .ag-header-cell-label { justify-content: center !important; }
.ag-theme-alpine .ag-cell { padding-left: 8px !important; padding-right: 8px !important; }
</style>
""", unsafe_allow_html=True)

# Estado inicial
if "turnos" not in st.session_state:
    saved = load_json(SHIFTS_JSON, {"turnos": {}})
    st.session_state.turnos = saved.get("turnos", {}) if isinstance(saved, dict) else {}
    if not isinstance(st.session_state.turnos, dict):
        st.session_state.turnos = {}

if "rules" not in st.session_state:
    st.session_state.rules = load_rules()

# planilha principal
if "schedule_df" not in st.session_state:
    st.session_state.schedule_df = None
if "weekday_row" not in st.session_state:
    st.session_state.weekday_row = None
if "active_year" not in st.session_state:
    st.session_state.active_year = None
if "active_month" not in st.session_state:
    st.session_state.active_month = None

# planilha IA separada
if "ai_schedule_df" not in st.session_state:
    st.session_state.ai_schedule_df = None
if "ai_weekday_row" not in st.session_state:
    st.session_state.ai_weekday_row = None
if "ai_plan_notes" not in st.session_state:
    st.session_state.ai_plan_notes = ""

if "groq_model" not in st.session_state:
    st.session_state.groq_model = GROQ_MODELS[0]


# Sidebar
with st.sidebar:
    st.header("Configurações")
    c1, c2 = st.columns(2)
    with c1:
        year = st.number_input("Ano", min_value=2020, max_value=2100, value=date.today().year, step=1)
    with c2:
        month = st.number_input("Mês", min_value=1, max_value=12, value=date.today().month, step=1)

    st.divider()
    st.subheader("LLMs da Croq Cloud")
    st.session_state.groq_model = st.selectbox("Modelo Groq", GROQ_MODELS, index=0)

    api_key_env = os.getenv("GROQ_API_KEY", "").strip()
    st.caption(f"GROQ_API_KEY detectada: {'SIM' if bool(api_key_env) else 'NÃO'}")

    if st.button("Testar GROQ agora"):
        if not api_key_env:
            st.error("Não encontrei GROQ_API_KEY no ambiente. Defina nas Secrets (Streamlit Cloud) ou no terminal e reinicie.")
        else:
            try:
                resp = groq_test_minimal(api_key_env, st.session_state.groq_model)
                st.success(f"Teste OK. Resposta: {resp}")
            except Exception as e:
                st.error(str(e))

    st.divider()
    st.subheader("Banco de dados das configurações")

    bundle = export_database_bundle(st.session_state.turnos, st.session_state.rules)
    st.download_button(
        "Exportar banco de dados",
        data=json.dumps(bundle, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="escala_db.json",
        mime="application/json",
        use_container_width=True
    )

    up = st.file_uploader("Importar banco de dados", type=["json"])
    if up is not None:
        try:
            obj = json.loads(up.read().decode("utf-8"))
            norm_turnos, norm_rules = import_database_bundle(obj)
            st.session_state.turnos = norm_turnos
            st.session_state.rules = norm_rules

            # reseta planilhas (porque o cadastro mudou)
            st.session_state.schedule_df = None
            st.session_state.weekday_row = None
            st.session_state.ai_schedule_df = None
            st.session_state.ai_weekday_row = None
            st.session_state.ai_plan_notes = ""

            st.success("Importação concluída! Regerando a tela...")
            st.rerun()
        except Exception as e:
            st.error(f"Falha ao importar: {e}")

    st.divider()
    st.subheader("Turnos e Colaboradores")

    new_turno = st.text_input("Novo turno", placeholder="Ex: Manhã")
    if st.button("Adicionar turno"):
        t = new_turno.strip()
        if t and t not in st.session_state.turnos:
            st.session_state.turnos[t] = []
            persist_turnos_and_employees(st.session_state.turnos)
            st.success(f"Turno '{t}' adicionado.")
        else:
            st.warning("Turno vazio ou já existe.")

    if st.session_state.turnos:
        turno_sel = st.selectbox("Selecione um turno", list(st.session_state.turnos.keys()))
        new_person = st.text_input("Adicionar colaborador", placeholder="Nome do colaborador")
        if st.button("Adicionar colaborador ao turno"):
            p = new_person.strip()
            if p:
                if p not in st.session_state.turnos[turno_sel]:
                    st.session_state.turnos[turno_sel].append(p)
                    persist_turnos_and_employees(st.session_state.turnos)
                    st.success(f"'{p}' adicionado em {turno_sel}.")
                else:
                    st.warning("Esse colaborador já está nesse turno.")
            else:
                st.warning("Nome vazio.")

        if st.session_state.turnos[turno_sel]:
            rem = st.selectbox("Remover colaborador", ["(nenhum)"] + st.session_state.turnos[turno_sel])
            if st.button("Remover selecionado"):
                if rem != "(nenhum)":
                    st.session_state.turnos[turno_sel].remove(rem)
                    persist_turnos_and_employees(st.session_state.turnos)
                    st.success(f"'{rem}' removido de {turno_sel}.")
        else:
            st.caption("Sem colaboradores neste turno.")
    else:
        st.info("Nenhum turno ainda. Adicione um turno para começar.")

    st.divider()
    if st.button("Gerar planilha"):
        df, wrow, _ = build_schedule_df(int(year), int(month), st.session_state.turnos)
        st.session_state.schedule_df = df
        st.session_state.weekday_row = wrow
        st.session_state.active_year = int(year)
        st.session_state.active_month = int(month)
        st.success("Planilha gerada.")


# Ajuste automático ao mudar mês/ano (planilha principal)
year_i = int(year)
month_i = int(month)

if st.session_state.active_year != year_i or st.session_state.active_month != month_i:
    df_current, wrow_current, _ = ensure_month_shape(
        st.session_state.schedule_df,
        year_i,
        month_i,
        st.session_state.turnos
    )
    st.session_state.schedule_df = df_current
    st.session_state.weekday_row = wrow_current
    st.session_state.active_year = year_i
    st.session_state.active_month = month_i

schedule_df = st.session_state.schedule_df
weekday_row = st.session_state.weekday_row

st.subheader(f"{MESES_PT.get(month_i, str(month_i))} / {year_i}")

feriados_mes = get_holidays_for_month(year_i, month_i)
rules_texts = [r.get("text", "") for r in st.session_state.rules]

# ----------------------------
# Grid (AgGrid) - PRINCIPAL + PDF AO LADO
# ----------------------------
if schedule_df is None or schedule_df.empty:
    st.warning("Adicione turnos e colaboradores no menu à esquerda para a planilha aparecer.")
else:
    st.caption("Legenda: T=Trabalhando | F=Folga | X=Fechado | A=Atestado | B=Banco de horas | V=Férias")
    st.caption("Dica: selecione uma célula e pressione T/F/X/A/B/V para mudar direto pelo teclado.")

    updated = render_aggrid(schedule_df, weekday_row, key_prefix="principal")

    updated, weekday_row2, _ = ensure_month_shape(updated, year_i, month_i, st.session_state.turnos)
    st.session_state.schedule_df = updated
    st.session_state.weekday_row = weekday_row2

    pdf_buffer_main = make_pdf(
        st.session_state.schedule_df,
        st.session_state.weekday_row if st.session_state.weekday_row is not None else {},
        year_i,
        month_i,
        rules_texts,
        feriados_mes
    )
    st.download_button(
        "Baixar em PDF",
        data=pdf_buffer_main.getvalue(),
        file_name=f"escala_principal_{month_i:02d}_{year_i}.pdf",
        mime="application/pdf",
        use_container_width=False
    )


# ----------------------------
# Considerações do mês
# ----------------------------
st.markdown("---")
st.markdown("<h3 style='text-align:center;'>Considerações do mês</h3>", unsafe_allow_html=True)

left_sp, center, right_sp = st.columns([0.2, 9.6, 0.2])
with center:
    if feriados_mes:
        st.write("**Feriados do mês:**")
        st.write(" • " + " | ".join([f"{d.strftime('%d/%m')}: {name}" for d, name in feriados_mes]))
    else:
        st.write("**Feriados do mês:** (não informado)")

    dias_mes_atual = calendar.monthrange(year_i, month_i)[1]
    y_prev, m_prev = prev_month_year(year_i, month_i)
    dias_mes_passado = calendar.monthrange(y_prev, m_prev)[1]

    folgas_prev_txt = f"{(dias_mes_passado / 7):.2f}".replace(".", ",")
    folgas_atual_txt = f"{(dias_mes_atual / 7):.2f}".replace(".", ",")

    st.write(f"**Mês passado tiveram resultado ({dias_mes_passado} / 7) = {folgas_prev_txt} dias de folga**")
    st.write(f"**Nesse mês cada colaborador deve ter resultado ({dias_mes_atual} / 7) = {folgas_atual_txt} dias de folga**")

    st.write("**Dias do mês por dia da semana:**")
    mapa = days_by_weekday_map(year_i, month_i)
    for dia_sem in DIAS_SEMANA_PT:
        nums = ", ".join(str(n) for n in mapa[dia_sem])
        st.write(f"- **{dia_sem}**: {nums}")


# ----------------------------
# Considerações (salva sugestão) + botão IA abaixo
# ----------------------------
st.markdown("---")
st.markdown("<h3 style='text-align:center;'>Considerações</h3>", unsafe_allow_html=True)

left_sp, center, right_sp = st.columns([0.2, 9.6, 0.2])
with center:
    new_tag = st.text_input(
        "Adicionar consideração",
        placeholder="Ex: Maria folga 2 domingos no mês",
        label_visibility="collapsed"
    )
    add_tag = st.button("Adicionar Consideração", use_container_width=True)

    if add_tag:
        t = new_tag.strip()
        if t:
            norm_t = normalize_text(t)
            existing_norm = [normalize_text(r.get("text", "")) for r in st.session_state.rules]

            if norm_t in existing_norm:
                st.warning("Essa consideração já existe exatamente igual.")
            else:
                api_key = os.getenv("GROQ_API_KEY", "").strip()
                suggestion = ""

                if api_key:
                    try:
                        prev_texts = [r.get("text", "") for r in st.session_state.rules]
                        ctx = build_llm_context(year_i, month_i, prev_texts)
                        prompt = (
                            f"{ctx}\n\n"
                            f"NOVA CONSIDERAÇÃO: {t}\n\n"
                            "Sugira como aplicar isso na escala deste mês usando os dias corretos. "
                            "Se envolver 'domingo(s)', cite as datas de DOM do mês. "
                            "Resposta curta."
                        )
                        suggestion = groq_suggest_short(prompt, api_key=api_key, model=st.session_state.groq_model) or ""
                    except Exception as e:
                        suggestion = f"(Falha ao gerar sugestão: {e})"
                else:
                    suggestion = "(Defina GROQ_API_KEY para gerar sugestão automática.)"

                st.session_state.rules.append({"text": t, "suggestion": suggestion})
                persist_rules(st.session_state.rules)
                st.rerun()

    if st.session_state.rules:
        st.write("**Considerações feitas:**")
        for i, r in enumerate(list(st.session_state.rules)):
            txt = r.get("text", "")
            sug = r.get("suggestion", "")

            box = st.container()
            with box:
                cA, cB = st.columns([10, 2])
                with cA:
                    st.write(f"• {txt}")
                with cB:
                    if st.button("Remover", key=f"rm_rule_{i}"):
                        st.session_state.rules.pop(i)
                        persist_rules(st.session_state.rules)
                        st.rerun()

                if sug:
                    st.caption(f"**Sugestão da LLM:** {sug}")
                else:
                    st.caption("**Sugestão da LLM:** (não gerada)")

        st.markdown("")
        st.markdown("**Gerar planilha separada pela IA:**")
        gerar_esboco = st.button("Gerar escala com IA", use_container_width=True)

        if gerar_esboco:
            api_key = os.getenv("GROQ_API_KEY", "").strip()
            if not api_key:
                st.error("Não encontrei GROQ_API_KEY. Defina nas Secrets/ambiente e reinicie.")
            elif not st.session_state.turnos:
                st.error("Cadastre pelo menos 1 turno e 1 colaborador antes de gerar o esboço.")
            else:
                with st.spinner("Gerando esboço com IA (Groq) do zero (ignorando edições)..."):
                    try:
                        df_ai, wrow_ai, _ = build_schedule_df(year_i, month_i, st.session_state.turnos)
                        st.session_state.ai_schedule_df = df_ai
                        st.session_state.ai_weekday_row = wrow_ai

                        texts = [rr.get("text", "") for rr in st.session_state.rules]
                        enforce = should_enforce_same_shift_not_same_day(texts)

                        plan = groq_generate_schedule_plan(
                            api_key=api_key,
                            model=st.session_state.groq_model,
                            year_i=year_i,
                            month_i=month_i,
                            turnos=st.session_state.turnos,
                            tags=texts,
                        )

                        st.session_state.ai_plan_notes = (plan.get("notes") or "").strip()

                        st.session_state.ai_schedule_df = apply_plan_to_schedule_df(
                            schedule_df=st.session_state.ai_schedule_df,
                            plan=plan,
                            year_i=year_i,
                            month_i=month_i,
                            turnos=st.session_state.turnos,
                            enforce_shift_unique=enforce,
                        )

                        st.success("Esboço IA gerado do zero! (Edições anteriores foram descartadas)")
                        if st.session_state.ai_plan_notes:
                            st.caption(f"**Notas da IA:** {st.session_state.ai_plan_notes}")

                        st.rerun()

                    except Exception as e:
                        st.error(f"Falha ao gerar esboço IA: {e}")
    else:
        st.caption("Nenhuma consideração adicionada ainda.")


# ----------------------------
# Grid (AgGrid) - ESBOÇO IA + PDF AO LADO
# ----------------------------
if st.session_state.ai_schedule_df is not None and not st.session_state.ai_schedule_df.empty:
    st.markdown("---")
    st.subheader("PLanilha gerada por IA")
    st.caption("Valide se os dados estão certos, caso não estejam pode alterar direto na planilha")
    st.caption("Legenda: T=Trabalhando | F=Folga | X=Fechado | A=Atestado | B=Banco de horas | V=Férias")

    ai_df = st.session_state.ai_schedule_df
    ai_wrow = st.session_state.ai_weekday_row if st.session_state.ai_weekday_row is not None else {}

    updated_ai = render_aggrid(ai_df, ai_wrow, key_prefix="ia")

    updated_ai, ai_wrow2, _ = ensure_month_shape(updated_ai, year_i, month_i, st.session_state.turnos)
    st.session_state.ai_schedule_df = updated_ai
    st.session_state.ai_weekday_row = ai_wrow2

    pdf_buffer_ai = make_pdf(
        st.session_state.ai_schedule_df,
        st.session_state.ai_weekday_row if st.session_state.ai_weekday_row is not None else {},
        year_i,
        month_i,
        rules_texts,
        feriados_mes
    )
    st.download_button(
        "Baixar em PDF",
        data=pdf_buffer_ai.getvalue(),
        file_name=f"escala_esboco_ia_{month_i:02d}_{year_i}.pdf",
        mime="application/pdf",
        use_container_width=False
    )

if holidays is None and year_i != 2026:
    st.info("Obs.: o pacote 'holidays' não está disponível; feriados automáticos só estão garantidos para 2026 (dicionário fixo).")
