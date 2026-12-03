"""dashboard: NBIM voting decision support (Hybrid RAG + Jev v2 + Gated Judge)."""

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src import data as paths
from src.data import ROOT as REPO_ROOT
from src.models.scoring import prf
from src.rag.corpus import canonicalize_section_id

ROOT = Path(REPO_ROOT)

DATA = Path(paths.OUTPUTS) / "dashboard"
PREDICTIONS = DATA / "predictions_main.csv"
VOTES = ROOT / "data" / "raw" / "real_votes.csv"

ROUTE = {"human_review": "Manuell vurdering", "automatic": "Automatisk"}
SOURCE = {
    "rule in code": "Regel i kode",
    "rag_jev_ranker": "RAG + Jev v2 + seksjonsrangerer",
    "voting principle": "Stemmeprinsipp (støtt styret)",
    "": "–",
}
TYPE = {
    "DIRECTOR_ELECTION": "Styrevalg",
    "AUDITOR": "Revisor",
    "FIN_STATEMENTS": "Årsregnskap",
    "DISCHARGE": "Ansvarsfrihet",
    "DIVIDEND": "Utbytte",
    "OTHER_MGMT": "Annet fra ledelsen",
    "SAY_ON_PAY": "Lederlønn",
    "SAY_ON_PAY_FREQ": "Hyppighet lønnsavstemning",
    "ROUTINE": "Rutinesak",
    "DIRECTOR_PAY": "Styrehonorar",
    "EQUITY_PLAN": "Aksjeprogram",
    "ARTICLES": "Vedtekter",
    "SHARE_ISSUANCE": "Aksjeutstedelse",
    "SHARE_REPURCHASE": "Tilbakekjøp",
    "RPT": "Nærstående transaksjoner",
    "OTHER_BUSINESS": "Eventuelt",
    "SHP_OTHER": "Aksjonærforslag, annet",
    "MERGER": "Fusjon/oppkjøp",
    "SHP_SUSTAINABILITY": "Aksjonærforslag, bærekraft",
    "SHP_GOVERNANCE": "Aksjonærforslag, styring",
    "ANTITAKEOVER": "Oppkjøpsvern",
    "SHP_INDEP_CHAIR": "Aksjonærforslag, uavhengig styreleder",
    "DUAL_CLASS": "Aksjeklasser",
    "CLASSIFY_BOARD": "Styrestruktur",
}
SORT = {
    "Møtedato": ("meeting_date", False),
    "Manuell vurdering først": ("_review_first", True),
    "Sikkerhet": ("confidence", False),
    "Risiko for MOT": ("p_combined", False),
    "Selskap": ("company", True),
    "Forslagstype": ("Type", True),
    "Land": ("country", True),
    "Anbefaling": ("vote", True),
}

# Colours: explicit text and background, so they read in both light and dark themes.
VOTE_STYLE = {
    "MOT": ("#f8d7da", "#842029"),
    "AVSTÅ": ("#fff3cd", "#664d03"),
    "FOR": ("#d1e7dd", "#0f5132"),
}
HIGH, MEDIUM = 0.90, 0.70  # confidence bands
DEFAULT_MIN_CONFIDENCE = (
    0.0  # nothing is hidden: an unsure suggestion against the board is what a person should see
)
BADGE = {"MOT": "red", "AVSTÅ": "orange", "FOR": "green"}

st.set_page_config(page_title="Stemmegivningsagenten", page_icon="🗳️", layout="wide")
st.html("""<style>
[data-testid="stMetricValue"] { font-size: clamp(1.25rem, 2.1vw, 2.25rem); }
[data-testid="stMetricValue"] *, [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] *,
[data-testid="stMetricLabel"] * {
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
</style>""")


def confidence_band(c):
    return (
        ("høy", "green", VOTE_STYLE["FOR"])
        if c >= HIGH
        else ("middels", "orange", VOTE_STYLE["AVSTÅ"])
        if c >= MEDIUM
        else ("lav", "red", VOTE_STYLE["MOT"])
    )


def styled(table):
    """The recommendation highlighted, and confidence coloured by band."""

    def vote(v):
        bg, fg = VOTE_STYLE.get(v, ("", ""))
        return f"background-color: {bg}; color: {fg}; font-weight: 700" if bg else ""

    def conf(c):
        bg, fg = confidence_band(c)[2]
        return f"background-color: {bg}; color: {fg}; font-weight: 600"

    return (
        table.style.map(vote, subset=["Anbefaling"])
        .map(conf, subset=["Sikkerhet"])
        .format({"Sikkerhet": pct})
    )


LEGEND = (
    f"**Anbefaling:** :red-background[MOT] · :orange-background[AVSTÅ] · :green-background[FOR] — "
    f"**Sikkerhet:** :green-background[høy ≥ {HIGH:.0%}] · :orange-background[middels {MEDIUM:.0%}–{HIGH:.0%}] · "
    f":red-background[lav < {MEDIUM:.0%}]"
).replace("%", " %")


# ---------------------------------------------------------------- data


@st.cache_data(show_spinner=False)
def load(path, modified=None):
    """Read predictions, invalidating Streamlit's cache when file modification time changes."""
    del modified  # The argument participates in Streamlit's cache key.
    df = pd.read_csv(path, dtype={"meeting_id": str, "item_no": str}, keep_default_na=False)
    for c in ("confidence", "p_combined"):
        df[c] = pd.to_numeric(df[c])
    for c in ("p_base", "p_jev", "p_haiku"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Type"] = df["proposal_type"].map(TYPE).fillna(df["proposal_type"])
    df["Rute"] = df["route"].map(ROUTE)
    df["Kilde for sitering"] = df["citation_source"].map(SOURCE).fillna(df["citation_source"])
    df["Årsak til vurdering"] = df.apply(review_why, axis=1)
    df["_review_first"] = (df["route"] != "human_review").astype(int)
    df["Riktig"] = df.apply(lambda r: r["nbim_vote"] == r["vote"], axis=1)
    return df


def review_why(r):
    """Why a proposal goes to a person, in words."""
    out = []
    codes = r["review_reason"].split(";") if r["review_reason"] else []
    if "review_band" in codes:
        if r["vote"] != r["mgmt_rec"]:
            out.append("Avviker fra styret")
        elif r["vote"] in ("MOT", "AVSTÅ"):
            out.append(f"Anbefaler {r['vote']}")
        else:
            out.append("Usikker sannsynlighet")
    names = {
        "rule_needs_person": "Regel slo til, ikke betrodd ennå",
        "instruction_in_text": "Mistenkelig instruksjon i teksten",
        "low_confidence": "Lav sikkerhet / ukjent selskap",
        "unbacked_against": "Forslag mot styret uten aktiv regel eller tidligere MOT",
        "company_fact": "Selskapsfaktum krever vurdering",
        "missing_mgmt_rec": "Styrets anbefaling mangler",
    }
    out += [names[c] for c in codes if c in names]
    return "; ".join(out) if out else "–"


def metrics(df):
    """Precision, recall, F1, MOT reached, and exact GVG citation accuracy."""
    pred, actual = df["vote"] == "MOT", df["nbim_vote"] == "MOT"
    p, r, f1, _, _, _ = prf(pred.tolist(), actual.tolist())
    reached = int((actual & ((df["route"] == "human_review") | pred)).sum())
    gvg = df[df["rationale_section"].str.startswith("GVG ")]
    gvg_hits = (
        int(
            sum(
                canonicalize_section_id(str(c)) == canonicalize_section_id(str(g))
                for c, g in zip(gvg["citation"], gvg["rationale_section"])
            )
        )
        if len(gvg)
        else 0
    )
    return p, r, f1, reached, int(actual.sum()), gvg_hits, len(gvg)


def pct(x):
    return f"{100 * x:.1f} %".replace(".", ",")


@st.cache_data(show_spinner=False)
def votes_file():
    """NBIM's published votes, for the history behind each recommendation (earlier meetings only)."""
    return pd.read_csv(VOTES, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def earlier_votes(company_id, company, date):
    """NBIM's votes at this company at meetings before `date`, newest first. These are inputs, not the answer."""
    v = votes_file()
    mine = v[
        (v["company_id"] == str(company_id))
        if company_id and not str(company_id).startswith("new:")
        else (v["company"].str.lower() == str(company).lower())
    ]
    mine = mine[(mine["meeting_date"] < date) & mine["nbim_vote"].isin(["FOR", "MOT", "AVSTÅ"])]
    return pd.DataFrame(
        {
            "Dato": mine["meeting_date"],
            "Forslag": mine["proposal_text"],
            "Styret": mine["mgmt_rec"],
            "NBIM stemte": mine["nbim_vote"],
            "Seksjon": mine["rationale_section"],
            "NBIMs begrunnelse": mine["rationale_text"],
        }
    ).sort_values("Dato", ascending=False)


def show_documents(r, docs):
    """The documents the recommendation rests on, each filed before the meeting, and NBIM's earlier votes."""
    st.markdown("**Dokumenter brukt som grunnlag** (levert før møtet)")
    lines = []
    for d in docs:
        name = f"[{d['label']}]({d['url']})" if d["url"] else d["label"]
        lines.append(f"- {name} · levert {d['filed']} · {d['about']}")
    edition = r.get("guideline_edition") or ""
    if edition:
        lines.append(
            f"- NBIMs stemmeretningslinjer (Global Voting Guidelines), {edition}-utgaven"
            + (f": punkt {r['citation']}" if r.get("citation") and r["citation"] != "P.1" else "")
        )
    if not docs:
        lines.insert(
            0,
            "- Ingen selskapsdokumenter i datagrunnlaget for dette landet (vi har SEC for USA, EDINET for "
            "Japan og DART for Sør-Korea).",
        )
    st.markdown("\n".join(lines))
    if any(d["url"] and "edinet-fsa" in d["url"] for d in docs):
        st.caption(
            "EDINET-lenkene åpner EDINETs offentlige dokumentvisning etter dokument-ID. Adressen virker, men er ikke "
            "dokumentert av EDINET."
        )
    past = earlier_votes(r.get("company_id"), r["company"], r["meeting_date"])
    with st.expander(
        f"NBIMs tidligere stemmer i selskapet ({len(past)} forslag før {r['meeting_date']})"
    ):
        if len(past):
            st.dataframe(
                past,
                hide_index=True,
                width="stretch",
                height=260,
                column_config={
                    "Forslag": st.column_config.TextColumn("Forslag", width="large"),
                    "NBIMs begrunnelse": st.column_config.TextColumn(
                        "NBIMs begrunnelse", width="large"
                    ),
                },
            )
        else:
            st.caption("Ingen tidligere stemmer i datagrunnlaget.")


def md_escape(text):
    """Text shown literally in markdown (no stray emphasis, links or HTML from the documents)."""
    return re.sub(r"([\\`*_{}\[\]<>#|~$])", r"\\\1", " ".join(str(text).split()))


def navigation_position(view):
    """The row the details show. Reset to the first row when the selection changes."""
    s = st.session_state
    signature = hash(tuple(view["meeting_id"] + "-" + view["item_no"]))
    if s.get("nav_signature") != signature:
        s["nav_signature"], s["nav_pos"], s["nav_last_pick"] = signature, 0, None
    table_state = s.get("table")
    picked = (
        list(table_state["selection"]["rows"])
        if table_state and table_state.get("selection")
        else []
    )
    if picked and picked != s.get("nav_last_pick"):
        s["nav_pos"] = picked[0]
    s["nav_last_pick"] = picked
    s["nav_pos"] = min(max(int(s.get("nav_pos", 0)), 0), max(len(view) - 1, 0))
    return s["nav_pos"]


def move(step, n):
    """Forrige/Neste: one row up or down, within the selection."""
    st.session_state["nav_pos"] = min(max(st.session_state.get("nav_pos", 0) + step, 0), n - 1)


def show_details(r, fasit, docs=None):
    """One proposal: recommendation, confidence, RAG candidates, guideline, documents, and fasit."""
    if docs is None:
        docs = json.loads(r.get("documents") or "[]")
    st.markdown(f"#### {r['company']} · {r['meeting_date']}")
    main = docs[0] if docs and docs[0]["url"] else None
    st.markdown(
        f"**Forslag:** [{r['proposal_text']}]({main['url']}) ↗"
        if main
        else f"**Forslag:** {r['proposal_text']}"
    )
    if main:
        st.caption(f"Lenken åpner {main['label'].lower()}, levert {main['filed']}.")
    band, colour, _ = confidence_band(float(r["confidence"]))
    st.markdown(
        f"**Anbefaling:** :{BADGE.get(r['vote'], 'gray')}-background[**{r['vote']}**] · "
        f"**Sikkerhet:** :{colour}-background[{band} ({pct(float(r['confidence']))})]"
    )
    if r.get("confidence_basis"):
        st.caption(f"Sikkerheten bygger på: {r['confidence_basis']}.")

    c = st.columns(5)
    c[0].metric("Anbefaling", r["vote"])
    c[1].metric(
        "Sikkerhet", pct(r["confidence"]), help="Modellens sannsynlighet for den anbefalte stemmen"
    )
    c[2].metric(
        "Risiko for MOT",
        pct(r["p_combined"]),
        help="Kalibrert sannsynlighet for at NBIM stemmer mot styrets anbefaling",
    )
    c[3].metric(
        "Jev v2 (RAG)",
        "–" if pd.isna(r.get("p_jev")) or r.get("p_jev") == "" else pct(float(r["p_jev"])),
        help="Sannsynlighet fra typesafe/jev-1.14 over topp-8 hentede retningslinjer",
    )
    c[4].metric(
        "Haiku 5.5 (portvakt)",
        "–" if pd.isna(r.get("p_haiku")) or r.get("p_haiku") == "" else pct(float(r["p_haiku"])),
        help="Andremodell som kun kjøres på forslag med høy risiko eller regel/faktum",
    )
    st.markdown(
        f"**Styrets anbefaling:** {r['mgmt_rec']} · **Type:** {TYPE.get(r['proposal_type'], r['proposal_type'])}"
        f" · **Rute:** {ROUTE.get(r['route'], r['route'])}"
        + (f" ({review_why(r)})" if r["route"] == "human_review" else "")
    )
    st.markdown("**Retningslinje**")
    st.info(r["guideline_text"] or "Ingen retningslinje funnet: en person avgjør.")
    rag_caption = f"Kilde for siteringen: {SOURCE.get(r['citation_source'], r['citation_source'])}"
    if r.get("reranked_sections"):
        top_secs = ", ".join(str(r["reranked_sections"]).split("|")[:5])
        rag_caption += f" · Topp rangerte GVG-kandidater: {top_secs}"
    st.caption(rag_caption)

    reasons = [x for x in str(r["reasons"]).split(" | ") if x]
    if reasons:
        st.markdown(
            "**Relevant informasjon og retningslinjer** (fakta, portvakt-begrunnelse og NBIMs historikk)"
        )
        for reason in reasons:
            st.markdown(f"- {md_escape(reason)}")
    show_documents(r, docs)
    if fasit and r.get("nbim_vote"):
        ok = "✅ samme som anbefalingen" if r["nbim_vote"] == r["vote"] else "❌ ulik anbefalingen"
        st.markdown(f"**Fasit – NBIM stemte:** {r['nbim_vote']} ({ok})")
        if r.get("rationale_text"):
            st.caption(
                f"NBIMs begrunnelse ({r.get('rationale_section') or 'uten seksjon'}): {r['rationale_text']}"
            )


ABOUT = """
- **Anbefaling:** FOR, MOT eller AVSTÅ. Uten grunn til å avvike følger verktøyet styrets anbefaling.
- **Hybrid RAG + Jev v2 + portvakt:**
  1. **Ren tekst-RAG (Topp 8):** henter de 8 mest relevante seksjonene i NBIMs Global Voting Guidelines og posisjonsnotater (uten lekkasje fra `avledet` eller fasit).
  2. **Jev v2 (`typesafe/jev-1.14`):** rangerer de 8 hentede retningslinjene med anonymisert historikk og selskapsfakta levert før møtet, og kombineres med en lært seksjonsrangerer for sitering.
  3. **Kronologisk grunnmodell + portvakt (`anthropic/claude-haiku-5.5`):** forslag med forhøyet risiko (`p_base ≥ 5 %`) eller aktivt regel-/faktasignal sendes gjennom en uavhengig språkmodell og kombineres via kryssvalidert stacking (`< 2026`).
- **Risiko for MOT:** kalibrert sannsynlighet for at NBIM stemmer mot styrets anbefaling. Alle vekter og terskler er tilpasset strengt på tidligere år (`< 2026`).
- **Sikkerhet:** modellens sannsynlighet for den anbefalte stemmen: risikoen når anbefalingen går mot styret, ellers 1 minus risikoen.
- **Automatisk vs. manuell vurdering:** verktøyet automatiserer bare klare saker (og aldri forslag mot styret uten aktiv regel eller tidligere MOT-stemme på samme sak). Sikkerhetsflagg, ukjente selskaper, suspenderte regler og usikre saker sendes alltid til en person.
- **Retningslinje:** ordrett sitat med sidetall fra NBIMs stemmeretningslinjer (2025-utgaven). «Prinsipp» (`P.1`) betyr at verktøyet følger styret automatisk.

**Datagrunnlaget**
- 1 539 forslag i 2026 fra NBIMs publiserte stemmer, med alle vurderinger lagret lokalt.
- Dashbordet gjør aldri API-kall; kjør `python run.py predict` for å gjenskape prediksjonene uten nettverk.
"""

# ---------------------------------------------------------------- page

st.title("🗳️ Stemmegivningsagenten")
st.caption(
    "Hybrid RAG + Jev v2 + portvakt for FOR / MOT / AVSTÅ på generalforsamlinger, med begrunnelse, "
    "ordrett sitert retningslinje og sikkerhet. Systemet foreslår; en person tar avgjørelsen ved manuell vurdering."
)

tab_overview, tab_about = st.tabs(["📊 Oversikt", "ℹ️ Om modellen"])

with tab_overview:
    if not PREDICTIONS.exists():
        st.warning(
            "Fant ingen prediksjoner. Kjør `python run.py predict` fra rotmappen først (ingen API-kall)."
        )
    else:
        with st.sidebar:
            st.header("Utvalg")
            df = load(str(PREDICTIONS), PREDICTIONS.stat().st_mtime)
            fasit = st.toggle("Vis fasit (NBIMs faktiske stemme)", value=True)
            only_data = st.toggle(
                "Bare forslag med dokument bak",
                value=False,
                help="Viser bare møter der et selskapsdokument levert før møtet er lenket: SEC for amerikanske "
                "noteringer, EDINET for Japan og DART for Sør-Korea.",
            )
            df_all = df
            if only_data:
                df = df[df["document_url"] != ""]
            years = st.multiselect("År", sorted(df["year"].unique(), reverse=True), default=[])
            votes = st.multiselect("Anbefaling", ["FOR", "MOT", "AVSTÅ"], default=[])
            route = st.radio("Rute", ["Alle", "Manuell vurdering", "Automatisk"], horizontal=True)
            types = st.multiselect("Forslagstype", sorted(df["Type"].unique()))
            countries = st.multiselect("Land", sorted(df["country"].unique()))
            board = st.radio("Styrets anbefaling", ["Alle", "FOR", "MOT"], horizontal=True)
            search = st.text_input("Søk i selskap eller forslag")
            min_conf = st.slider(
                "Minste sikkerhet",
                0.0,
                1.0,
                DEFAULT_MIN_CONFIDENCE,
                0.05,
                help="Skjuler forslag med lavere sikkerhet. Sett til 0 for å se alle forslag.",
            )
            st.header("Sortering")
            sort_by = st.selectbox("Sorter etter", list(SORT))
            descending = st.toggle("Synkende", value=not SORT[sort_by][1])

        view = df[df["year"].isin(years)] if years else df
        if votes:
            view = view[view["vote"].isin(votes)]
        if route != "Alle":
            view = view[view["Rute"] == route]
        if types:
            view = view[view["Type"].isin(types)]
        if countries:
            view = view[view["country"].isin(countries)]
        if board != "Alle":
            view = view[view["mgmt_rec"] == board]
        if search:
            hit = view["company"].str.contains(search, case=False, regex=False) | view[
                "proposal_text"
            ].str.contains(search, case=False, regex=False)
            view = view[hit]
        hidden = view[view["confidence"] < min_conf]
        view = view[view["confidence"] >= min_conf]
        column, _ = SORT[sort_by]
        view = view.sort_values(
            [column, "meeting_date", "company", "item_no"],
            ascending=[not descending, False, True, True],
            kind="stable",
        )

        k = st.columns(5)
        k[0].metric("Forslag", f"{len(view):,}".replace(",", " "))
        k[1].metric("Anbefalt MOT", int((view["vote"] == "MOT").sum()))
        k[2].metric("Anbefalt AVSTÅ", int((view["vote"] == "AVSTÅ").sum()))
        n_review = int((view["route"] == "human_review").sum())
        k[3].metric(
            "Til manuell vurdering",
            n_review,
            delta=f"{pct(n_review / len(view))} av utvalget" if len(view) else None,
            delta_color="off",
            delta_arrow="off",
        )
        k[4].metric("Gj.sn. sikkerhet", pct(view["confidence"].mean()) if len(view) else "–")
        if fasit and len(view):
            p, r, f1, reached, n_mot, gvg_hits, n_gvg = metrics(view)
            f = st.columns(5)
            f[0].metric(
                "Presisjon på MOT",
                pct(p),
                help="Andelen av de anbefalte MOT-stemmene der NBIM faktisk stemte MOT.",
            )
            f[1].metric(
                "Recall på MOT",
                pct(r),
                help="Andelen av NBIMs faktiske MOT-stemmer som systemet anbefalte MOT på.",
            )
            f[2].metric(
                "F1 på MOT", pct(f1), help="Det harmoniske gjennomsnittet av presisjon og recall."
            )
            f[3].metric(
                "MOT foreslått eller sett",
                f"{reached} av {n_mot}",
                help="NBIMs faktiske MOT-stemmer som enten ble anbefalt MOT eller sendt til manuell vurdering.",
            )
            f[4].metric(
                "Eksakt GVG-sitering",
                f"{pct(gvg_hits / n_gvg)}" if n_gvg else "–",
                delta=f"{gvg_hits} av {n_gvg}" if n_gvg else None,
                delta_color="off",
                delta_arrow="off",
                help="Andelen forslag med NBIM GVG-begrunnelse der topp-1 sitert seksjon treffer eksakt.",
            )

        pos = navigation_position(view)
        table = pd.DataFrame(
            {
                "▶": ["▶" if i == pos else "" for i in range(len(view))],
                "Dato": view["meeting_date"],
                "Selskap": view["company"],
                "Land": view["country"],
                "Forslag": view["proposal_text"],
                "Dokument": view["document_url"].replace("", None),
                "Type": view["Type"],
                "Styret": view["mgmt_rec"],
                "Anbefaling": view["vote"],
                "Sikkerhet": view["confidence"],
                "Risiko for MOT": view["p_combined"],
                "Rute": view["Rute"],
                "Årsak til vurdering": view["Årsak til vurdering"],
                "Retningslinje": view["citation"].where(view["citation"] != "P.1", "Prinsipp"),
                "Kilde for sitering": view["Kilde for sitering"],
            }
        )
        if fasit:
            table["NBIM stemte"] = view["nbim_vote"]
            table["Riktig"] = view["Riktig"]
        config = {
            "▶": st.column_config.Column("", width=28, help="Raden som vises i detaljene under"),
            "Sikkerhet": st.column_config.Column(
                "Sikkerhet", help="Modellens sannsynlighet for den anbefalte stemmen"
            ),
            "Anbefaling": st.column_config.Column(
                "Anbefaling",
                help="Systemets forslag. En person avgjør alt som går til manuell vurdering.",
            ),
            "Risiko for MOT": st.column_config.ProgressColumn(
                "Risiko for MOT", format="percent", min_value=0.0, max_value=1.0
            ),
            "Forslag": st.column_config.TextColumn("Forslag", width="large"),
            "Dokument": st.column_config.LinkColumn(
                "Dokument",
                display_text="Åpne ↗",
                help="Hoveddokumentet for møtet: innkallingen (proxy) eller årsrapporten",
            ),
            "Riktig": st.column_config.CheckboxColumn("Riktig"),
        }
        st.markdown(LEGEND)
        notes = []
        omitted = (
            int(
                (
                    (df_all["year"].isin(years) if years else True) & (df_all["document_url"] == "")
                ).sum()
            )
            if only_data
            else 0
        )
        if omitted:
            notes.append(
                f"{omitted:,} forslag uten selskapsdokumenter er utelatt (bryteren «Bare forslag med dokument bak»).".replace(
                    ",", " "
                )
            )
        if len(hidden):
            notes.append(
                f"«Minste sikkerhet» ({pct(min_conf)}) skjuler {len(hidden)} forslag, hvorav "
                f"{int((hidden['vote'] == 'MOT').sum())} anbefalt MOT. Sett den til 0 for å se alle."
            )
        st.caption(
            " ".join(
                notes
                + [
                    "Klikk på en rad, eller bruk Forrige/Neste (pil venstre/høyre), for å se hvorfor "
                    "systemet anbefaler som det gjør."
                ]
            )
        )
        st.dataframe(
            styled(table),
            column_config=config,
            hide_index=True,
            width="stretch",
            height=420,
            on_select="rerun",
            selection_mode="single-row",
            key="table",
        )
        st.download_button(
            "⬇️ Last ned utvalget som CSV",
            view.drop(columns=["_review_first"]).to_csv(index=False).encode("utf-8"),
            file_name="anbefalinger.csv",
            mime="text/csv",
        )

        st.divider()
        if len(view):
            nav = st.columns([1, 3, 1], vertical_alignment="center")
            nav[0].button(
                "◀ Forrige",
                key="nav_prev",
                shortcut="left",
                on_click=move,
                args=(-1, len(view)),
                disabled=pos == 0,
                width="stretch",
                help="Forrige rad i tabellen.",
            )
            nav[1].markdown(
                f"Forslag **{pos + 1}** av {len(view)} i utvalget", text_alignment="center"
            )
            nav[2].button(
                "Neste ▶",
                key="nav_next",
                shortcut="right",
                on_click=move,
                args=(1, len(view)),
                disabled=pos == len(view) - 1,
                width="stretch",
                help="Neste rad i tabellen.",
            )
            show_details(view.iloc[pos].to_dict(), fasit)

with tab_about:
    st.subheader("Hva tallene betyr")
    st.markdown(ABOUT)
