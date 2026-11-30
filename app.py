"""Tableau de bord - Prix de l'immobilier, Silicon Valley et baie de San Francisco (century21.com)
Pipeline : collecte Selenium (plusieurs villes, plusieurs pages) -> nettoyage -> analyse -> modèle -> estimation par quartier
Lancement : streamlit run app.py
"""
import os, json
import numpy as np
import pandas as pd
import pandas
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

FICHIER = "Properties Report.csv"
EN_LIGNE = os.path.exists("/mount/src")   # vrai sur Streamlit Community Cloud : pas de navigateur pour Selenium
FICHIER_MODELE = "modele_prix.joblib"
FICHIER_METRIQUES = "metriques.json"
PRIX_MIN = 100_000
MIN_PAR_QUARTIER = 3
VARIABLES = ["Area", "Beds", "Baths", "Type", "Ville", "Zip"]
COULEURS_TYPES = {"Maison": "#3b82f6", "Appartement": "#f97316"}
PALETTE = ["#2563eb", "#16a34a", "#f97316", "#9333ea", "#0891b2", "#e11d48", "#ca8a04", "#475569"]

st.set_page_config(page_title="ImmoInsight - Silicon Valley", page_icon=":material/home_work:", layout="wide")

# ---------------------------------------------------------------- Style
st.markdown("""
<style>
.stApp { background: radial-gradient(1200px 600px at 70% -10%, #13224a 0%, #0b1020 45%, #090d18 100%); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f1f4b 0%, #0b1533 60%, #0a1128 100%);
                            border-right: 1px solid rgba(148,163,184,.12); }
[data-testid="stSidebar"] * { color: #e2e8f0; }
[data-testid="stSidebarNav"]::before { content: "⌂  ImmoInsight"; white-space: pre;
    display: block; text-align: center; color: #fff; font-size: 1.35rem; font-weight: 800; line-height: 1.6;
    padding: 0 0 1.1rem 0; margin-bottom: .6rem; border-bottom: 1px solid rgba(148,163,184,.18); }
[data-testid="stSidebarNav"] a { border-radius: 12px; padding: .45rem .8rem; margin: .12rem 0; }
[data-testid="stSidebarNav"] a span { font-weight: 600; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: linear-gradient(90deg, #2563eb, #3b82f6);
                            box-shadow: 0 6px 18px rgba(37,99,235,.45); }
[data-testid="stSidebarNav"] a:hover { background: rgba(59,130,246,.18); }
.block-container { padding-top: 2.2rem; max-width: 1250px; }
.brand { text-align: center; padding: .4rem 0 1rem 0; }
.brand .logo { font-size: 2.1rem; color: #60a5fa; line-height: 1; }
.brand .nom { font-size: 1.45rem; font-weight: 800; color: #fff; }
.brand .nom span { color: #60a5fa; }
.brand .slogan { font-style: italic; color: #94a3b8 !important; font-size: .82rem; }
.projet { background: rgba(255,255,255,.06); border: 1px solid rgba(148,163,184,.15); border-radius: 14px;
          padding: .9rem 1rem; font-size: .82rem; line-height: 1.5; }
.projet b { color: #fff; }
.hero { position: relative; overflow: hidden; border-radius: 22px; padding: 2.4rem 2.4rem 2.1rem 2.4rem;
        background: linear-gradient(120deg, #1e3a8a 0%, #1d4ed8 55%, #2563eb 100%);
        box-shadow: 0 20px 50px rgba(37,99,235,.35); margin-bottom: 1.4rem; }
.hero h1 { color: #fff; font-size: 2.15rem; line-height: 1.2; margin: 0 0 .7rem 0; max-width: 62%; }
.hero p { color: #dbeafe; font-size: 1.05rem; margin: 0 0 1.1rem 0; max-width: 58%; }
.chip { display: inline-block; background: rgba(15,23,42,.35); border: 1px solid rgba(255,255,255,.18);
        color: #fff; padding: .3rem .85rem; border-radius: 999px; font-size: .85rem; font-weight: 600; margin: 0 .4rem .4rem 0; }
.hero svg { position: absolute; right: 2rem; bottom: 0; opacity: .9; }
.titre { position: relative; overflow: hidden; border-radius: 18px; padding: 1.4rem 1.8rem; margin-bottom: 1.3rem;
         background: linear-gradient(120deg, #1e3a8a 0%, #2563eb 100%); box-shadow: 0 14px 34px rgba(37,99,235,.3); }
.titre h2 { color: #fff; margin: 0; font-size: 1.65rem; }
.titre p { color: #dbeafe; margin: .35rem 0 0 0; }
.kpi { background: linear-gradient(135deg, var(--c) 0%, var(--d) 100%); border-radius: 14px; padding: 1rem 2.6rem 2.4rem 1.15rem;
       height: 100%; min-height: 132px; position: relative; overflow: hidden; box-shadow: 0 12px 28px var(--o); }
.kpi .lab { color: rgba(255,255,255,.88) !important; font-size: .78rem; font-weight: 700; letter-spacing: .06em;
            text-transform: uppercase; position: relative; z-index: 2; }
.kpi .ic { position: absolute; top: .8rem; right: .95rem; font-size: 1.15rem; opacity: .9; z-index: 2; }
.kpi .val { color: #fff !important; font-size: clamp(1.35rem, 2vw, 2rem); font-weight: 800; line-height: 1.2;
            white-space: nowrap; margin-top: .35rem; position: relative; z-index: 2; }
.kpi .sub { color: rgba(255,255,255,.78) !important; font-size: .78rem; margin-top: .2rem; position: relative; z-index: 2; }
.kpi svg { position: absolute; left: 0; right: 0; bottom: 0; width: 100%; height: 34px; z-index: 1; }
.section { color: #e2e8f0; font-size: .82rem; font-weight: 800; letter-spacing: .08em; text-transform: uppercase;
           border-left: 3px solid #3b82f6; padding: .15rem 0 .15rem .65rem; margin: 1.2rem 0 .6rem 0; }
.etapes { display: flex; flex-wrap: wrap; align-items: stretch; justify-content: space-between; gap: .5rem; margin: .2rem 0 1.4rem 0; }
.etape { flex: 1; min-width: 130px; background: rgba(255,255,255,.05); border: 1px solid rgba(148,163,184,.18);
         border-radius: 14px; padding: .85rem .8rem; text-align: center; color: #e2e8f0; font-weight: 700; }
.etape .ic { font-size: 1.5rem; display: block; margin-bottom: .2rem; }
.etape .d { font-weight: 400; color: #94a3b8; font-size: .78rem; }
.fleche { color: #60a5fa; font-size: 1.3rem; font-weight: 800; align-self: center; }
.carte { background: #ffffff; color: #0f172a; border-radius: 18px; padding: 1.3rem 1.5rem; box-shadow: 0 10px 28px rgba(0,0,0,.35); }
.carte h4 { color: #1e3a8a; margin-top: 0; }
.carte li { margin-bottom: .45rem; color: #334155; }
.prix { background: linear-gradient(120deg, #1d4ed8, #7c3aed); color: white; border-radius: 22px; padding: 1.7rem;
        text-align: center; box-shadow: 0 18px 40px rgba(124,58,237,.35); }
.prix .lab { color: #e0e7ff; font-size: 1rem; font-weight: 600; }
.prix .val { font-size: 2.9rem; font-weight: 800; color: #fff; line-height: 1.2; }
.prix .int { color: #c7d2fe; font-size: .95rem; }
div[data-testid="stPlotlyChart"] { background: #151d33; border: 1px solid rgba(148,163,184,.14); border-radius: 14px;
                                   padding: .5rem; box-shadow: 0 10px 28px rgba(0,0,0,.35); }
[data-testid="stVerticalBlockBorderWrapper"] { background: #151d33; border-radius: 14px !important;
                                                border-color: rgba(148,163,184,.18) !important; }
.stTabs [data-baseweb="tab-list"] { gap: .4rem; }
.stTabs [data-baseweb="tab"] { background: rgba(255,255,255,.05); border-radius: 10px; padding: .4rem .9rem; }
.stTabs [aria-selected="true"] { background: #2563eb !important; }
.stTabs [aria-selected="true"] p { color: #fff !important; }
h5 { color: #e2e8f0; }
[data-testid="stWidgetLabel"] p { color: #e2e8f0 !important; font-weight: 600; font-size: .95rem; }
[data-testid="stCaptionContainer"] p { color: #94a3b8 !important; }
.form-titre { color: #60a5fa; font-weight: 800; font-size: .8rem; letter-spacing: .08em; text-transform: uppercase;
              margin: .2rem 0 .4rem 0; padding-bottom: .3rem; border-bottom: 1px solid rgba(148,163,184,.2); }
.stApp p, .stApp li, .stApp label { color: #e2e8f0; }

</style>
""", unsafe_allow_html=True)

BARRES_SVG = ('<svg width="230" height="120" viewBox="0 0 230 120">'
              + "".join(f'<rect x="{10 + i*22}" y="{120 - h}" width="14" height="{h}" rx="3" fill="rgba(147,197,253,{.35 + i*.06:.2f})"/>'
                        for i, h in enumerate([22, 30, 26, 40, 48, 44, 60, 72, 86, 100]))
              + '<polyline points="17,92 39,86 61,88 83,74 105,66 127,70 149,54 171,44 193,30 215,14" fill="none" '
                'stroke="#e0f2fe" stroke-width="2.5"/><circle cx="215" cy="14" r="5" fill="#fff"/></svg>')


def titre(texte, sous_titre=""):
    st.markdown(f'<div class="titre"><h2>{texte}</h2><p>{sous_titre}</p></div>', unsafe_allow_html=True)

TEINTES = {"bleu": ("#2563eb", "#1e3a8a"), "orange": ("#f97316", "#c2410c"), "vert": ("#16a34a", "#166534"),
           "violet": ("#7c3aed", "#4c1d95"), "rose": ("#e11d48", "#9f1239"), "cyan": ("#0891b2", "#155e75")}

def sparkline(valeurs):
    v = np.asarray(valeurs, dtype=float)
    if len(v) < 2 or np.ptp(v) == 0:
        return ""
    x = np.linspace(0, 200, len(v)); y = 56 - (v - v.min()) / np.ptp(v) * 40
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    return (f'<svg viewBox="0 0 200 58" preserveAspectRatio="none"><polygon points="0,58 {pts} 200,58" '
            f'fill="#ffffff" fill-opacity=".13"/><polyline points="{pts}" fill="none" stroke="#ffffff" '
            f'stroke-opacity=".45" stroke-width="1.8"/></svg>')

def kpi(col, label, valeur, sous="", teinte="bleu", icone="", courbe=None):
    c, d = TEINTES[teinte]
    col.markdown(f'<div class="kpi" style="--c:{c}; --d:{d}; --o:{c}40"><div class="ic">{icone}</div>'
                 f'<div class="lab">{label}</div><div class="val">{valeur}</div><div class="sub">{sous}</div>'
                 f'{sparkline(courbe) if courbe is not None else ""}</div>', unsafe_allow_html=True)

def section(texte):
    st.markdown(f'<div class="section">{texte}</div>', unsafe_allow_html=True)

def dollars(x):
    return f"{x:,.0f} $".replace(",", " ")

def histo(serie, n=14):
    return np.histogram(serie.dropna(), bins=n)[0]

def style_fig(fig, h=420):
    titre_fig = fig.layout.title.text
    fig.update_layout(height=h, margin=dict(l=20, r=20, t=58, b=20), paper_bgcolor="#151d33", plot_bgcolor="#151d33", separators=", ",
                      font=dict(family="Source Sans Pro, sans-serif", color="#cbd5e1", size=13),
                      legend=dict(orientation="h", y=-0.22, x=0, title_text="", font=dict(color="#cbd5e1")),
                      title=dict(text=titre_fig.upper() if titre_fig else None, x=0.01, xanchor="left",
                                 font=dict(size=14, color="#e2e8f0", family="Source Sans Pro, sans-serif")),
                      hoverlabel=dict(bgcolor="#0f172a", font_size=13, font_color="#f8fafc", bordercolor="#3b82f6"))
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.2)", linecolor="rgba(148,163,184,.25)",
                     automargin=True, title_standoff=12)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.2)", linecolor="rgba(148,163,184,.25)",
                     automargin=True, title_standoff=12)
    return fig

def jauge(valeur, mini, maxi, titre_j, suffixe="", repere=None, couleur="#3b82f6", h=260):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=valeur, number=dict(suffix=suffixe, font=dict(size=28, color="#f8fafc"), valueformat=",.0f"),
        title=dict(text=titre_j.upper(), font=dict(size=13, color="#e2e8f0")),
        gauge=dict(axis=dict(range=[mini, maxi], tickcolor="#64748b", tickfont=dict(color="#94a3b8", size=11)),
                   bar=dict(color=couleur, thickness=.32), bgcolor="#0f172a", borderwidth=0,
                   steps=[dict(range=[mini, maxi], color="rgba(148,163,184,.12)")],
                   threshold=dict(line=dict(color="#f97316", width=4), thickness=.85, value=repere) if repere else None)))
    fig.update_layout(height=h, margin=dict(l=45, r=45, t=70, b=15), paper_bgcolor="#151d33", separators=", ",
                      font=dict(family="Source Sans Pro, sans-serif", color="#cbd5e1"))
    return fig

def aire_degrade(serie, titre_a, axe, couleurs=("#7c3aed", "#2563eb"), n=30, h=330):
    comptes, bornes = np.histogram(serie.dropna(), bins=n)
    x = (bornes[:-1] + bornes[1:]) / 2
    fig = go.Figure(go.Scatter(x=x, y=comptes, mode="lines", line=dict(color=couleurs[0], width=2.5, shape="spline"),
                               fill="tozeroy", fillgradient=dict(type="vertical",
                               colorscale=[[0, "rgba(37,99,235,0.05)"], [1, couleurs[0]]]),
                               hovertemplate=f"{axe} : %{{x:,.0f}}<br>Annonces : %{{y}}<extra></extra>"))
    fig.update_layout(title=titre_a, xaxis_title=axe, yaxis_title="Nombre d'annonces")
    return style_fig(fig, h)

# ---------------------------------------------------------------- Collecte

import re, time
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException

# Villes de la Silicon Valley et de la baie de San Francisco (les 6 premières viennent du lien commenté du sujet)
VILLES = {"Santa Clara": "santa-clara", "San Jose": "san-jose", "Sunnyvale": "sunnyvale",
          "Cupertino": "cupertino", "Milpitas": "milpitas", "Campbell": "campbell",
          "Mountain View": "mountain-view", "Palo Alto": "palo-alto", "Los Altos": "los-altos",
          "Los Gatos": "los-gatos", "Saratoga": "saratoga", "Fremont": "fremont",
          "Morgan Hill": "morgan-hill", "Gilroy": "gilroy", "Menlo Park": "menlo-park",
          "Redwood City": "redwood-city", "San Mateo": "san-mateo", "Newark": "newark",
          "Union City": "union-city", "Hayward": "hayward"}
URL_VILLE = "https://www.century21.com/homes/list/city/ca/{}"
MAX_PAGES = 25          # plafond de pages par ville (la collecte s'arrête avant s'il n'y a plus de nouvelles annonces)

def chercher(motif, texte):
    # Renvoie l'information trouvée, ou None si elle est absente
    m = re.search(motif, texte, flags=re.IGNORECASE)
    return m.group(1) if m else None

def extraire_annonces(html, ville_recherche):
    """Repère les cartes d'annonces (à partir de "MLS#") et extrait leurs champs."""
    soup = BeautifulSoup(html, "html.parser")
    cards = []
    for tag in soup.find_all(string=re.compile(r"MLS#")):
        card = tag.parent
        while card is not None and not re.search(r"\$[\d,]+", card.get_text(" ")):
            card = card.parent
        if card is not None and not any(card is k for k in cards):
            cards.append(card)

    li = []
    for card in cards:
        texte = card.get_text("\n", strip=True)
        d = {"MLS": chercher(r"MLS#\s*(\S+)", texte),
             "Price": chercher(r"(\$[\d,]+)", texte)}
        # Adresse : "3014 Alexander Avenue, Santa Clara, CA 95051"
        ligne = next((l for l in texte.split("\n") if re.search(r",\s*[A-Z]{2}\s+\d{5}", l)), None)
        if ligne:
            rue, _, reste = ligne.partition(",")
            d["Address"] = rue.strip()
            d["Locality"] = reste.replace(",", "").strip()
        else:
            d["Address"] = d["Locality"] = None
        d["Beds"] = chercher(r"(\d+)\s*beds?", texte)
        d["Half Baths"] = chercher(r"(\d+)\s*half\s*baths?", texte)
        sans_half = re.sub(r"\d+\s*half\s*baths?", "", texte, flags=re.IGNORECASE)
        d["Baths"] = chercher(r"(\d+)\s*baths?", sans_half)
        d["Area(sq-ft)"] = chercher(r"([\d,]+)\s*sq\.?\s*ft", texte)
        d["Ville_recherche"] = ville_recherche
        li.append(d)
    return li

DEFILER = """
const el = [...document.querySelectorAll('*')].find(e => e.textContent.includes('MLS#')
    && e.scrollHeight > e.clientHeight + 50 && ['auto','scroll'].includes(getComputedStyle(e).overflowY));
if (el) el.scrollTop = el.scrollHeight;
window.scrollTo(0, document.body.scrollHeight);
"""

def page_suivante(driver):
    """Clique sur le bouton "Next" s'il existe et est actif ; renvoie True si on a changé de page."""
    boutons = driver.find_elements(By.XPATH,
        "//*[self::a or self::button][contains(translate(normalize-space(.),'NEXT','next'),'next') "
        "or contains(translate(@aria-label,'NEXT','next'),'next')]")
    for b in boutons:
        if b.is_displayed() and b.get_attribute("disabled") is None \
           and "disabled" not in (b.get_attribute("class") or "").lower():
            driver.execute_script("arguments[0].scrollIntoView({block:'center'});", b)
            driver.execute_script("arguments[0].click();", b)
            return True
    return False

def collecter(villes=VILLES, max_pages=MAX_PAGES):
    """Parcourt chaque ville et ses pages successives ; une annonce = un numéro MLS."""
    annonces = {}
    driver = webdriver.Edge()     # une fenêtre Edge s'ouvre : ne pas la fermer
    try:
        for ville, slug in villes.items():
            try:
                driver.get(URL_VILLE.format(slug))
                WebDriverWait(driver, 30).until(
                    EC.presence_of_element_located((By.XPATH, "//*[contains(text(),'MLS#')]")))
            except TimeoutException:
                print(f"{ville} : aucune annonce chargée, ville ignorée")
                continue
            time.sleep(3)
            avant_ville = len(annonces)
            for page in range(1, max_pages + 1):
                # faire défiler pour charger toutes les annonces de la page
                for _ in range(5):
                    driver.execute_script(DEFILER); time.sleep(1.5)
                nouvelles = 0
                for a in extraire_annonces(driver.page_source, ville):
                    if a["MLS"] and a["MLS"] not in annonces:
                        annonces[a["MLS"]] = a; nouvelles += 1
                print(f"{ville} - page {page} : {nouvelles} nouvelles annonces")
                if nouvelles == 0 or not page_suivante(driver):
                    break
                time.sleep(4)
            print(f"   total {ville} : {len(annonces) - avant_ville}  |  cumul : {len(annonces)}")
            # sauvegarde après chaque ville : rien n'est perdu si la collecte s'interrompt
            pandas.DataFrame(list(annonces.values())).to_csv("collecte_en_cours.csv", index=False)
    finally:
        driver.quit()
    return pandas.DataFrame(list(annonces.values()))


# ---------------------------------------------------------------- Nettoyage
def nettoyer(brut, villes=VILLES):
    d = brut.copy()
    d["Price"] = pd.to_numeric(d["Price"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    d["Area"] = pd.to_numeric(d["Area(sq-ft)"].astype(str).str.replace(",", ""), errors="coerce")
    for col in ["Beds", "Baths"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    loc = d["Locality"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True).str.upper()
    parties = loc.str.extract(r"^(.*?)\s+[A-Z]{2}\s+(\d{5})$")
    d["Ville"], d["Zip"] = parties[0].str.title(), parties[1]
    # Type de bien déduit de l'adresse : un numéro de lot (#, Unit, Apt) signale un appartement en copropriété
    lot = d["Address"].astype(str).str.contains(r"#|\b(?:unit|apt|suite|ste)\b", case=False, regex=True)
    d["Type"] = np.where(lot, "Appartement", "Maison")

    journal = {"Annonces collectées": len(d)}
    d = d[d["Ville"].isin(list(villes))]
    journal["Hors villes ciblées"] = journal["Annonces collectées"] - len(d)
    n = len(d); d = d[d["Price"] >= PRIX_MIN]
    journal["Prix < 100 000 $ (loyers, erreurs)"] = n - len(d)
    n = len(d); d = d[d["Area"].notna()]
    journal["Sans surface"] = n - len(d)
    n = len(d); d = d[d["Area"].between(300, 15000) & ~(d["Beds"] > 12)]
    journal["Surfaces ou chambres aberrantes (terrains, immeubles)"] = n - len(d)
    n = len(d); d = d[d.groupby("Zip")["Zip"].transform("size") >= MIN_PAR_QUARTIER]
    journal["Quartiers de moins de 3 annonces"] = n - len(d)
    for col in ["Beds", "Baths"]:
        journal[f"{'Chambres' if col == 'Beds' else 'Salles de bain'} imputées (médiane)"] = int(d[col].isna().sum())
        d[col] = d[col].fillna(d[col].median())
    journal["Annonces retenues"] = len(d)
    d = d[["MLS", "Address", "Type", "Ville", "Zip", "Beds", "Baths", "Area", "Price"]].reset_index(drop=True)
    d["Prix_sqft"] = d.Price / d.Area
    return d, journal


@st.cache_data(show_spinner=False)
def charger(_stamp):
    brut = pd.read_csv(FICHIER, dtype=str)
    return nettoyer(brut)


# ---------------------------------------------------------------- Modèle
@st.cache_resource(show_spinner="Chargement du modèle...")
def modele_et_erreur(_stamp, data):
    """Charge le modèle enregistré par le notebook ; à défaut, l'estime sur les données."""
    try:
        import joblib
        with open(FICHIER_METRIQUES, encoding="utf-8") as f:
            met = json.load(f)
        if met.get("variables") == VARIABLES:
            mod = joblib.load(FICHIER_MODELE)
            mape = next(r["MAPE (%)"] for r in met["test"] if r["modèle"] == met["modele"])
            return mod, met["modele"], float(mape), "notebook"
    except Exception:
        pass
    prepa = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["Type", "Ville", "Zip"])],
                              remainder="passthrough")
    mod = Pipeline([("prepa", prepa), ("reg", RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                                                     random_state=42))])
    from sklearn.model_selection import cross_val_predict, KFold
    pred = np.exp(cross_val_predict(mod, data[VARIABLES], np.log(data.Price),
                                    cv=KFold(5, shuffle=True, random_state=42)))
    mape = float(100 * np.mean(np.abs(data.Price - pred) / data.Price))
    mod.fit(data[VARIABLES], np.log(data.Price))
    return mod, "Forêt aléatoire", mape, "dashboard"


def predire(mod, df):
    return np.exp(mod.predict(df[VARIABLES]))


# ---------------------------------------------------------------- Données
if not os.path.exists(FICHIER):
    st.error(f"Le fichier « {FICHIER} » est introuvable. Lancez d'abord le notebook (collecte) "
             "ou une collecte depuis la page « Données et collecte ».")
    st.stop()
stamp = os.path.getmtime(FICHIER)
data, journal = charger(stamp)
if len(data) < 20:
    st.error("Trop peu d'annonces exploitables après nettoyage.")
    st.stop()
stamp_mod = os.path.getmtime(FICHIER_MODELE) if os.path.exists(FICHIER_MODELE) else 0
modele, nom_modele, mape, origine = modele_et_erreur((stamp, stamp_mod), data)

TYPE = {"Area": float(data.Area.median()), "Beds": float(data.Beds.median()), "Baths": float(data.Baths.median()),
        "Type": "Maison"}
quartiers = (data.groupby(["Ville", "Zip"])
             .agg(Annonces=("Price", "size"), Prix_median=("Price", "median"), Prix_sqft=("Prix_sqft", "median"))
             .reset_index())
quartiers["Prix_maison_type"] = predire(modele, quartiers[["Ville", "Zip"]].assign(**TYPE))
quartiers["Quartier"] = quartiers.Ville + " · " + quartiers.Zip
COULEURS_VILLES = {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(sorted(data.Ville.unique()))}


# ================================================================ Pages
def page_accueil():
    st.markdown(f"""
    <div class="hero">
      <h1>Le marché immobilier de la Silicon Valley, quartier par quartier</h1>
      <p>Combien coûte une maison selon le quartier ? {len(data)} annonces century21.com collectées, analysées
      et un modèle pour estimer le prix de n'importe quelle maison.</p>
      <span class="chip">🏘️ {data.Ville.nunique()} villes · {data.Zip.nunique()} quartiers</span>
      <span class="chip">🌐 Selenium</span><span class="chip">🌲 {nom_modele}</span>
      {BARRES_SVG}
    </div>
    <div class="etapes">
      <div class="etape"><span class="ic">🌐</span>Collecte<div class="d">Selenium, {data.Ville.nunique()} villes</div></div><span class="fleche">➜</span>
      <div class="etape"><span class="ic">🧹</span>Nettoyage<div class="d">prix, surface, quartier</div></div><span class="fleche">➜</span>
      <div class="etape"><span class="ic">📊</span>Analyse<div class="d">villes et quartiers</div></div><span class="fleche">➜</span>
      <div class="etape"><span class="ic">🌲</span>Modélisation<div class="d">{nom_modele.lower()}</div></div><span class="fleche">➜</span>
      <div class="etape"><span class="ic">🏠</span>Estimation<div class="d">prix par quartier</div></div>
    </div>""", unsafe_allow_html=True)

    c = st.columns(4)
    kpi(c[0], "Annonces analysées", f"{len(data):,}".replace(",", " "), f"sur {journal['Annonces collectées']} collectées",
        "bleu", "🏠", histo(data.Area))
    kpi(c[1], "Villes · quartiers", f"{data.Ville.nunique()} · {data.Zip.nunique()}", "quartier = code postal",
        "vert", "📍", quartiers.sort_values("Annonces").Annonces.values)
    kpi(c[2], "Prix médian", dollars(data.Price.median()), f"{dollars(data.Prix_sqft.median())} par sq-ft",
        "orange", "💲", histo(data.Price))
    kpi(c[3], "Précision du modèle", f"± {mape:.0f} %", "erreur moyenne du modèle",
        "violet", "🎯", np.sort(quartiers.Prix_maison_type.values))

    st.write("")
    g1, g2 = st.columns([3, 2])
    q = quartiers.sort_values("Prix_maison_type")
    fig = px.bar(q, x="Prix_maison_type", y="Quartier", orientation="h", color="Ville",
                 color_discrete_map=COULEURS_VILLES, title="Prix estimé d'une maison type par quartier",
                 hover_data={"Prix_maison_type": ":,.0f", "Annonces": True, "Ville": False})
    fig.update_layout(xaxis_title="Prix estimé ($)", yaxis_title="", showlegend=False)
    g1.plotly_chart(style_fig(fig, max(380, 26 * len(q))), width="stretch", theme=None)
    v = data.groupby("Ville").agg(Annonces=("Price", "size")).reset_index()
    fig = px.pie(v, names="Ville", values="Annonces", hole=.55, color="Ville", color_discrete_map=COULEURS_VILLES,
                 title="Répartition des annonces")
    g2.plotly_chart(style_fig(fig, 380), width="stretch", theme=None)
    st.caption(f"Maison type : maison individuelle, {TYPE['Area']:,.0f} sq-ft, {TYPE['Beds']:.0f} chambres, {TYPE['Baths']:.0f} salles de bain "
               "(valeurs médianes de l'échantillon).")
    g3, g4 = st.columns([3, 2])
    g3.plotly_chart(aire_degrade(data.Price, "Distribution des prix affichés", "Prix ($)"), width="stretch", theme=None)
    g4.plotly_chart(jauge(100 - mape, 0, 100, "Fiabilité du modèle", " %", couleur="#22c55e", h=330),
                    width="stretch", theme=None)
    g4.caption(f"100 % moins l'erreur moyenne du modèle (± {mape:.0f} %) sur des annonces non utilisées pour l'apprentissage.")


def page_marche():
    titre("Marché immobilier par ville et par quartier", "Filtrer, survoler et zoomer sur les graphiques")
    f0, f1, f2, f3 = st.columns([1.3, 2, 2, 1.7])
    types = f0.multiselect("Type de bien", ["Maison", "Appartement"], default=["Maison", "Appartement"],
                           help="Déduit de l'adresse : un numéro de lot (#, Unit, Apt) signale un appartement.")
    villes = f1.multiselect("Villes affichées", sorted(data.Ville.unique()), default=sorted(data.Ville.unique()),
                            help="Retirer ou ajouter des villes à comparer.")
    pmin, pmax = int(data.Price.min() // 1e5) / 10, int(data.Price.max() // 1e5 + 1) / 10
    prix = f2.slider("Fourchette de prix (en millions de $)", pmin, pmax, (pmin, pmax), step=0.1, format="%.1f M$",
                     help="Faire glisser les deux poignées pour fixer le prix minimum et maximum.")
    ch = f3.slider("Nombre de chambres", int(data.Beds.min()), int(data.Beds.max()),
                   (int(data.Beds.min()), int(data.Beds.max())),
                   help="Faire glisser les deux poignées pour fixer le minimum et le maximum.")
    sel = data[data.Type.isin(types) & data.Ville.isin(villes) & data.Price.between(prix[0] * 1e6, prix[1] * 1e6) & data.Beds.between(*ch)]
    if sel.empty:
        st.info("Aucune annonce ne correspond aux filtres.")
        return

    c = st.columns(4)
    kpi(c[0], "Annonces", len(sel), f"{sel.Ville.nunique()} villes · {sel.Zip.nunique()} quartiers", "bleu", "🏠", histo(sel.Area))
    kpi(c[1], "Prix médian", dollars(sel.Price.median()), "distribution des prix", "orange", "💲", histo(sel.Price))
    kpi(c[2], "Surface médiane", f"{sel.Area.median():,.0f} sq-ft".replace(",", " "), f"≈ {sel.Area.median()*0.0929:,.0f} m²",
        "vert", "📐", histo(sel.Area))
    kpi(c[3], "Prix médian au sq-ft", dollars(sel.Prix_sqft.median()), "distribution du prix au sq-ft", "violet", "📊",
        histo(sel.Prix_sqft))
    st.write("")

    t1, t2, t3, t4 = st.tabs([":material/scatter_plot: Prix et surface", ":material/bar_chart: Comparaison des villes",
                          ":material/location_on: Quartiers", ":material/apartment: Maisons et appartements"])
    with t1:
        fig = px.scatter(sel, x="Area", y="Price", color="Ville", color_discrete_map=COULEURS_VILLES,
                         symbol="Type", symbol_map={"Maison": "circle", "Appartement": "diamond"},
                         hover_name="Address", hover_data={"Type": True, "Zip": True, "Beds": True, "Baths": True,
                                                           "Price": ":,.0f", "Area": ":,.0f"},
                         title="Prix selon la surface (survoler un point pour voir l'annonce)", opacity=.75)
        fig.update_layout(xaxis_title="Surface (sq-ft)", yaxis_title="Prix ($)")
        st.plotly_chart(style_fig(fig, 480), width="stretch", theme=None)
    with t2:
        a, b = st.columns(2)
        fig = px.box(sel, x="Ville", y="Price", color="Ville", color_discrete_map=COULEURS_VILLES,
                     title="Distribution des prix par ville", points="outliers")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Prix ($)")
        a.plotly_chart(style_fig(fig), width="stretch", theme=None)
        m = sel.groupby("Ville").Prix_sqft.median().sort_values().reset_index()
        fig = px.bar(m, x="Prix_sqft", y="Ville", orientation="h", color="Ville", color_discrete_map=COULEURS_VILLES,
                     title="Prix médian au sq-ft", text_auto=",.0f")
        fig.update_layout(showlegend=False, xaxis_title="$ par sq-ft", yaxis_title="")
        b.plotly_chart(style_fig(fig), width="stretch", theme=None)
    with t3:
        q = (sel.groupby(["Ville", "Zip"]).agg(Annonces=("Price", "size"), Prix_median=("Price", "median"),
                                              Surface_mediane=("Area", "median"), Prix_sqft=("Prix_sqft", "median"))
             .round(0).reset_index().sort_values("Prix_median", ascending=False))
        fig = px.treemap(q, path=["Ville", "Zip"], values="Annonces", color="Prix_sqft",
                         color_continuous_scale="Blues", labels={"Prix_sqft": "$ / sq-ft"}, title="Quartiers : taille = nombre d'annonces, couleur = prix au sq-ft")
        fig.update_traces(root_color="#151d33", marker=dict(line=dict(color="#151d33", width=2)))
        st.plotly_chart(style_fig(fig, 460), width="stretch", theme=None)
        st.dataframe(q, hide_index=True, width="stretch", column_config={
            "Prix_median": st.column_config.NumberColumn("Prix médian ($)", format="localized"),
            "Surface_mediane": st.column_config.NumberColumn("Surface médiane (sq-ft)", format="localized"),
            "Prix_sqft": st.column_config.ProgressColumn("Prix au sq-ft ($)", format="%.0f",
                                                         min_value=0, max_value=float(q.Prix_sqft.max()))})


    with t4:
        a, b = st.columns(2)
        tt = sel.groupby("Type").agg(Annonces=("Price", "size"), Prix_median=("Price", "median"),
                                     Surface_mediane=("Area", "median"), Prix_sqft=("Prix_sqft", "median")).round(0).reset_index()
        fig = px.bar(tt, x="Type", y="Prix_sqft", color="Type", color_discrete_map=COULEURS_TYPES, text_auto=",.0f",
                     title="Prix médian au sq-ft selon le type de bien")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="$ par sq-ft")
        a.plotly_chart(style_fig(fig, 380), width="stretch", theme=None)
        fig = px.histogram(sel, x="Price", color="Type", color_discrete_map=COULEURS_TYPES, nbins=30, barmode="overlay",
                           opacity=.75, title="Distribution des prix selon le type de bien")
        fig.update_layout(xaxis_title="Prix ($)", yaxis_title="Nombre d'annonces")
        b.plotly_chart(style_fig(fig, 380), width="stretch", theme=None)
        st.dataframe(tt, hide_index=True, width="stretch", column_config={
            "Type": "Type de bien", "Prix_median": st.column_config.NumberColumn("Prix médian ($)", format="localized"),
            "Surface_mediane": st.column_config.NumberColumn("Surface médiane (sq-ft)", format="localized"),
            "Prix_sqft": st.column_config.NumberColumn("Prix médian au sq-ft ($)", format="localized")})
        st.caption("Type déduit de l'adresse : un numéro de lot (#, Unit, Apt) signale un appartement en copropriété.")


def page_estimation():
    titre("Estimer le prix d'un bien", "Choisir le quartier et les caractéristiques : l'estimation se met à jour aussitôt")
    gauche, droite = st.columns([2, 3], gap="large")
    with gauche:
        with st.container(border=True):
            st.markdown('<div class="form-titre">1 · Localisation</div>', unsafe_allow_html=True)
            ville = st.selectbox("Ville", sorted(data.Ville.unique()),
                                 help="Ville où se situe le bien.")
            zips = sorted(data.loc[data.Ville == ville, "Zip"].unique())
            zip_ = st.selectbox("Quartier (code postal)", zips,
                                help="Le quartier est repéré par le code postal de l'annonce.")
            st.markdown('<div class="form-titre">2 · Caractéristiques du bien</div>', unsafe_allow_html=True)
            type_bien = st.segmented_control("Type de bien", ["Maison", "Appartement"], default="Maison",
                                             help="Maison individuelle ou appartement en copropriété.")
            type_bien = type_bien or "Maison"
            area = st.slider("Surface habitable (en pieds carrés, sq-ft)", 400, int(max(4500, data.Area.max())),
                             int(TYPE["Area"]), step=50, format="%d sq-ft",
                             help="1 sq-ft ≈ 0,093 m². Faire glisser le curseur pour changer la surface.")
            st.caption(f"Soit environ **{area * 0.0929:,.0f} m²**".replace(",", " "))
            beds = st.segmented_control("Nombre de chambres", [1, 2, 3, 4, 5, 6],
                                        default=min(6, int(TYPE["Beds"])), format_func=lambda v: f"{v}+" if v == 6 else str(v),
                                        help="Cliquer sur le nombre de chambres de la maison.")
            baths = st.segmented_control("Nombre de salles de bain", [1, 2, 3, 4, 5],
                                         default=min(5, int(TYPE["Baths"])), format_func=lambda v: f"{v}+" if v == 5 else str(v),
                                         help="Cliquer sur le nombre de salles de bain de la maison.")
            beds = beds if beds is not None else int(TYPE["Beds"])
            baths = baths if baths is not None else int(TYPE["Baths"])

    x = pd.DataFrame([{"Area": area, "Beds": beds, "Baths": baths, "Type": type_bien, "Ville": ville, "Zip": zip_}])
    prix = float(predire(modele, x)[0])
    bas, haut = prix * (1 - mape / 100), prix * (1 + mape / 100)
    q = quartiers[(quartiers.Ville == ville) & (quartiers.Zip == zip_)].iloc[0]

    with droite:
        st.markdown(f"""<div class="prix"><div class="lab">{type_bien} · {ville} {zip_}</div>
            <div class="val">{dollars(prix)}</div>
            <div class="int">Fourchette indicative : {dollars(bas)} – {dollars(haut)} (± {mape:.0f} %)</div></div>""",
                    unsafe_allow_html=True)
        st.write("")

        voisins = data[(data.Ville == ville) & (data.Zip == zip_)]
        fig = go.Figure()
        for t, sym in [("Maison", "circle"), ("Appartement", "diamond")]:
            v = voisins[voisins.Type == t]
            if len(v):
                fig.add_trace(go.Scatter(x=v.Area, y=v.Price, mode="markers", name=f"{t}s du quartier",
                                         marker=dict(color=COULEURS_TYPES[t], size=10, opacity=.7, symbol=sym),
                                         text=v.Address, hovertemplate="%{text}<br>%{x:,.0f} sq-ft<br>%{y:,.0f} $<extra></extra>"))
        fig.add_trace(go.Scatter(x=[area], y=[prix], mode="markers", name="Votre bien",
                                 marker=dict(color="#facc15", size=22, symbol="star", line=dict(color="white", width=1.5)),
                                 hovertemplate="Votre bien<br>%{x:,.0f} sq-ft<br>%{y:,.0f} $<extra></extra>"))
        fig.update_layout(title="Votre bien parmi les annonces du quartier", xaxis_title="Surface (sq-ft)",
                          yaxis_title="Prix ($)")
        st.plotly_chart(style_fig(fig, 360), width="stretch", theme=None)

    st.write("")
    c = st.columns(3)
    ecart = 100 * (prix / q.Prix_median - 1)
    kpi(c[0], "Prix médian du quartier", dollars(q.Prix_median), f"{q.Annonces} annonces dans le quartier", "vert", "🏘️")
    kpi(c[1], "Écart à la médiane du quartier", f"{ecart:+.0f} %", "selon la surface et les équipements", "orange", "↕️")
    kpi(c[2], "Prix estimé au sq-ft", dollars(prix / area), f"médiane du quartier : {dollars(q.Prix_sqft)}", "violet", "📐")
    st.write("")
    j1, j2 = st.columns([2, 3], gap="large")
    j1.plotly_chart(jauge(prix, float(voisins.Price.min()), float(voisins.Price.max()), "Position dans le quartier",
                          " $", repere=float(q.Prix_median), couleur="#7c3aed", h=300), width="stretch", theme=None)
    j1.caption("Arc : du prix le plus bas au plus élevé du quartier. Trait orange : prix médian du quartier.")
    with j2:
        section("Annonces comparables dans le quartier")
        meme_type = voisins[voisins.Type == type_bien]
        base = meme_type if len(meme_type) >= 3 else voisins
        proches = base.assign(diff=(base.Area - area).abs()).nsmallest(6, "diff")
        st.dataframe(proches[["Address", "Type", "Beds", "Baths", "Area", "Price"]], hide_index=True, width="stretch",
                     column_config={"Address": "Adresse", "Type": "Type", "Beds": "Chambres", "Baths": "Salles de bain",
                                    "Area": st.column_config.NumberColumn("Surface (sq-ft)", format="localized"),
                                    "Price": st.column_config.NumberColumn("Prix ($)", format="localized")})
        st.caption("Les 6 annonces du quartier du même type dont la surface est la plus proche "
                   "(tous types confondus s'il y en a moins de 3).")


def page_donnees():
    titre("Données et collecte", "Annonces century21.com collectées avec Selenium, puis nettoyées")
    c = st.columns(4)
    kpi(c[0], "Annonces collectées", journal["Annonces collectées"], "doublons supprimés (MLS)", "bleu", "🌐")
    kpi(c[1], "Annonces retenues", journal["Annonces retenues"], "après nettoyage", "vert", "🧹")
    kpi(c[2], "Villes", data.Ville.nunique(), f"{data.Ville.nunique()} villes parcourues", "orange", "🏙️")
    kpi(c[3], "Quartiers", data.Zip.nunique(), f"au moins {MIN_PAR_QUARTIER} annonces chacun", "violet", "📍")
    st.write("")

    a, b = st.columns([1, 2], gap="large")
    with a:
        with st.container(border=True):
            section("Journal de nettoyage")
            for k, v in journal.items():
                if k not in ("Annonces collectées", "Annonces retenues"):
                    st.markdown(f"- {k} : **{v}**")
        if EN_LIGNE:
            st.info("La collecte avec Selenium ouvre un navigateur : elle se lance en local, depuis le notebook "
                    "ou depuis ce tableau de bord exécuté sur l'ordinateur. La version en ligne présente les données "
                    "déjà collectées.", icon=":material/info:")
        else:
            with st.expander(":material/sync: Mettre à jour les données (nouvelle collecte)"):
                st.caption("Une fenêtre Edge s'ouvre et parcourt les villes choisies : ne pas la fermer. "
                           "Relancer ensuite le notebook pour réestimer le modèle.")
                vs = st.multiselect("Villes à collecter", list(VILLES), default=list(VILLES),
                                    help="Villes que Selenium va parcourir sur century21.com.")
                pages = st.slider("Nombre maximum de pages de résultats par ville", 1, 30, MAX_PAGES,
                                  help="La collecte passe à la ville suivante dès qu'une page n'apporte plus de nouvelles annonces.")
                if st.button("Lancer la collecte", type="primary", icon=":material/play_arrow:"):
                    with st.spinner("Collecte en cours..."):
                        try:
                            brut = collecter({v: VILLES[v] for v in vs}, pages)
                            brut.to_csv(FICHIER, index=False)
                            st.cache_data.clear(); st.cache_resource.clear()
                            st.success(f"{len(brut)} annonces collectées.")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Échec de la collecte : {e}")
    with b:
        recherche = st.text_input("Rechercher une adresse", "", placeholder="ex. : Washington Street",
                                  help="Filtre le tableau sur l'adresse saisie.")
        t = data if not recherche else data[data.Address.str.contains(recherche, case=False, na=False)]
        st.dataframe(t.drop(columns="Prix_sqft"), hide_index=True, width="stretch", height=420,
                     column_config={"Price": st.column_config.NumberColumn("Prix ($)", format="localized"),
                                    "Area": st.column_config.NumberColumn("Surface (sq-ft)", format="localized"),
                                    "Beds": "Chambres", "Baths": "Salles de bain", "Address": "Adresse", "Type": "Type de bien",
                                    "Zip": "Code postal"})
        st.download_button("Télécharger les données nettoyées (CSV)", data.to_csv(index=False).encode("utf-8"),
                           "maisons_nettoyees.csv", icon=":material/download:")


# ---------------------------------------------------------------- Navigation
PAGES = [
    ("accueil", page_accueil, "Accueil", ":material/home:"),
    ("marche", page_marche, "Marché par quartier", ":material/bar_chart:"),
    ("estimation", page_estimation, "Estimer un bien", ":material/calculate:"),
    ("donnees", page_donnees, "Données et collecte", ":material/database:"),
]
defaut = os.environ.get("C21_PAGE", "accueil")
pages = [st.Page(f, title=t, icon=i, url_path=k, default=(k == defaut)) for k, f, t, i in PAGES]

nav = st.navigation(pages)
with st.sidebar:
    st.write("")
    st.markdown(f"""<div class="projet"><b>TP Web Scraping · century21</b><br>ISSEA · ISE3 · filière DSM<br><br>
    Zone : {", ".join(sorted(data.Ville.unique()))}<br>
    Données : {len(data)} annonces, {data.Zip.nunique()} quartiers<br>
    Modèle : {nom_modele.lower()} (± {mape:.0f} %)</div>""", unsafe_allow_html=True)
nav.run()
