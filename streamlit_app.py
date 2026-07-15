import streamlit as st
import pandas as pd
import time
import os
import sys
import folium
from streamlit_folium import st_folium
from dotenv import load_dotenv

# ----------------------------------------------------
# 🔧 Python Compatibility Hack (Monkeypatch & Module Redirection)
# ----------------------------------------------------
import langchain_classic.agents

# Redirect the deprecated/modified langchain imports to the langchain_classic namespace
sys.modules['langchain_core.agents'] = langchain_classic.agents
sys.modules['langchain.agents'] = langchain_classic.agents

# Monkeypatch the langchain_core @tool decorator to auto-inject descriptions
# if a tool function does not have a docstring in Python 3.14+
import langchain_core.tools
original_tool = langchain_core.tools.tool

def custom_tool_decorator(*args, **kwargs):
    if len(args) == 1 and callable(args[0]):
        func = args[0]
        if not func.__doc__:
            func.__doc__ = f"Analyse or search tool for {func.__name__}."
        return original_tool(func, **kwargs)
    
    def decorator(func):
        if not func.__doc__:
            func.__doc__ = f"Analyse or search tool for {func.__name__}."
        return original_tool(*args, **kwargs)(func)
    return decorator

langchain_core.tools.tool = custom_tool_decorator

# Import langchain and core modules
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from scripts.agent.llm import get_llm
from scripts.agent.agent import tools, prompt as agent_prompt
from scripts.tools.rag_tool import rag_search
from scripts.tools.postgis_tool import protected_area_check
from scripts.rag.retriever import retrieve

# Enrich the imported prompt in-memory with precise parameters to fix Pydantic validation errors
if hasattr(agent_prompt, "messages") and len(agent_prompt.messages) > 0:
    system_msg = agent_prompt.messages[0]
    if hasattr(system_msg, "prompt") and hasattr(system_msg.prompt, "template"):
        system_msg.prompt.template += """

---
⚠️ INSTRUCTION SUPPLÉMENTAIRE TRÈS IMPORTANTE POUR L'UTILISATION DES OUTILS :
L'outil `spatial_analysis` DOIT être appelé avec les deux paramètres exacts :
- `latitude` (float)
- `longitude` (float)
Par exemple : spatial_analysis(latitude=36.8065, longitude=10.1815)
Ne jamais lui passer de paramètre 'query'.

L'outil `legal_search` DOIT être appelé avec le paramètre exact :
- `query` (string)
Par exemple : legal_search(query="étude d'impact sur l'environnement")
"""


# Load environment variables
load_dotenv()

# Page configuration - must be the first Streamlit call
st.set_page_config(
    page_title="Geo-RAG Environmental Compliance Auditor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling for UI
st.markdown("""
<style>
    /* Main container enhancements */
    .header-container {
        display: flex;
        align-items: center;
        margin-bottom: 25px;
        padding: 20px;
        background: linear-gradient(135deg, #f0fdf4 0%, #eff6ff 100%);
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }
    .logo-emoji {
        font-size: 3.5rem;
        margin-right: 20px;
    }
    .title-container {
        display: flex;
        flex-direction: column;
    }
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #1e3a8a;
        margin: 0;
        padding: 0;
        line-height: 1.2;
    }
    .main-subtitle {
        font-size: 1.1rem;
        color: #4b5563;
        margin: 5px 0 0 0;
        padding: 0;
    }
    
    /* Better style for status badges */
    .status-pill {
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
        margin: 5px 0;
    }
    .status-ok {
        background-color: #d1fae5;
        color: #065f46;
        border: 1px solid #a7f3d0;
    }
    .status-err {
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
    }
    .status-warning {
        background-color: #fef3c7;
        color: #92400e;
        border: 1px solid #fde68a;
    }
    
    /* Custom container cards */
    .dashboard-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.02);
        margin-bottom: 20px;
    }
    
    /* Agent Trace logging elements */
    .agent-log-step {
        background-color: #1e293b;
        color: #f8fafc;
        padding: 12px 16px;
        border-radius: 6px;
        font-family: 'Courier New', Courier, monospace;
        margin-bottom: 10px;
        border-left: 4px solid #3b82f6;
        font-size: 0.9rem;
    }
    
    .agent-log-output {
        background-color: #0f172a;
        color: #34d399;
        padding: 12px 16px;
        border-radius: 6px;
        font-family: 'Courier New', Courier, monospace;
        margin-bottom: 15px;
        border-left: 4px solid #10b981;
        font-size: 0.85rem;
        max-height: 250px;
        overflow-y: auto;
        white-space: pre-wrap;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# 📋 Presets Definition
# ----------------------------------------------------
PRESETS = {
    "Ichkeul (Parc National - Protected)": {
        "lat": 37.149378,
        "lon": 9.658582,
        "question": "Projet d'installation d'un éco-lodge touristique à proximité immédiate du lac Ichkeul avec système d'assainissement autonome."
    },
    "Boukornine (Parc National - Protected)": {
        "lat": 36.696263,
        "lon": 10.351178,
        "question": "Projet d'élargissement des pistes d'accès forestières et installation d'une antenne relais GSM sur le flanc du Djebel Boukornine."
    },
    "Chambi (Parc National - Protected)": {
        "lat": 35.203597,
        "lon": 8.697569,
        "question": "Aménagement d'une route goudronnée transversale pour désenclaver les populations locales à travers le parc national de Chambi."
    },
    "Tunis Centre (Zone Urbaine - Non-Protected)": {
        "lat": 36.806500,
        "lon": 10.181500,
        "question": "Création d'une unité industrielle pilote de tri et compactage de déchets de papier et plastique recyclables."
    }
}

# Initialize session state for user inputs
if 'lat' not in st.session_state:
    st.session_state.lat = 36.806500
if 'lon' not in st.session_state:
    st.session_state.lon = 10.181500
if 'question' not in st.session_state:
    st.session_state.question = "Projet d'installation d'une station pilote de production d'énergie solaire photovoltaïque raccordée au réseau."

def load_preset(name):
    p = PRESETS[name]
    st.session_state.lat = p["lat"]
    st.session_state.lon = p["lon"]
    st.session_state.question = p["question"]

# ----------------------------------------------------
# 🏥 Health Check Helper Functions
# ----------------------------------------------------
def check_postgres():
    try:
        import psycopg2
        conn = psycopg2.connect(
            host="localhost",
            database="georag",
            user="postgres",
            password="1234",
            port="5432",
            connect_timeout=2
        )
        conn.close()
        return True, "Base de données PostGIS active sur localhost:5432"
    except Exception as e:
        return False, f"Impossible de se connecter : {e}"

def check_ollama():
    try:
        import urllib.request
        import json
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=2) as response:
            res = json.loads(response.read().decode())
            models = [m['name'] for m in res.get('models', [])]
            return True, f"Ollama actif. Modèles dispos : {', '.join(models)}"
    except Exception as e:
        return False, f"Ollama injoignable sur le port 11434 (vérifiez s'il tourne localement) : {e}"

def check_openrouter():
    try:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            return False, "Clé OPENROUTER_API_KEY absente du fichier .env"
        import urllib.request
        import json
        req = urllib.request.Request("https://openrouter.ai/api/v1/auth/key")
        req.add_header("Authorization", f"Bearer {api_key}")
        with urllib.request.urlopen(req, timeout=3) as response:
            res = json.loads(response.read().decode())
            if res.get("data", {}).get("is_valid", False):
                limit = res.get('data', {}).get('limit', 'N/A')
                return True, f"Clé OpenRouter valide. Limite d'utilisation : {limit}"
            return False, "Clé renvoyée comme invalide par OpenRouter"
    except Exception as e:
        return False, f"Impossible de valider la clé OpenRouter : {e}"

def check_faiss():
    try:
        from scripts.rag.retriever import FAISS_FOLDER
        if os.path.exists(FAISS_FOLDER):
            files = os.listdir(FAISS_FOLDER)
            return True, f"Index FAISS chargé avec succès ({len(files)} fichiers dans le dossier)"
        return False, f"Dossier FAISS introuvable à : {FAISS_FOLDER}"
    except Exception as e:
        return False, f"Erreur lors de la vérification de l'index FAISS : {e}"

# ----------------------------------------------------
# 🤖 LangChain Agent Builder (Cached)
# ----------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_cached_agent(provider):
    """
    Instantiates and caches the AgentExecutor for the selected provider.
    Uses the agent prompt imported from scripts.agent.agent.
    """
    llm = get_llm(provider)
    agent = create_tool_calling_agent(llm, tools, agent_prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        return_intermediate_steps=True
    )
    return executor

# ----------------------------------------------------
# 🖥️ Sidebar Layout
# ----------------------------------------------------
st.sidebar.image("https://img.icons8.com/color/96/000000/globe--v1.png", width=70)
st.sidebar.markdown("# Configuration de l'Agent")
st.sidebar.markdown("Configurez le modèle et chargez des exemples de test.")

# Provider Selector
provider = st.sidebar.selectbox(
    "Fournisseur LLM",
    ["ollama", "openrouter"],
    help="Sélectionnez 'ollama' pour une exécution locale (Llama3.1:8b) ou 'openrouter' pour utiliser l'API Cloud."
)

st.sidebar.markdown("---")

# Presets Section
st.sidebar.markdown("### 📋 Exemples Prédéfinis")
st.sidebar.markdown("Cliquez sur un bouton pour charger des coordonnées et une description réelles.")
for name in PRESETS.keys():
    if st.sidebar.button(name, use_container_width=True):
        load_preset(name)
        st.rerun()

# ----------------------------------------------------
# 🖥️ Main Dashboard Header
# ----------------------------------------------------
st.markdown("""
<div class="header-container">
    <div class="logo-emoji">🌍</div>
    <div class="title-container">
        <h1 class="main-title">Geo-RAG Environmental Compliance Auditor</h1>
        <p class="main-subtitle">Système expert d'évaluation et de conformité environnementale par RAG & Analyse Spatiale en Tunisie</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Main Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🤖 Agent de Conformité",
    "🗺️ Visualisation Spatiale",
    "🧪 Sandbox des Outils",
    "🏥 Santé du Système"
])

# ----------------------------------------------------
# 🤖 Tab 1: Compliance Agent
# ----------------------------------------------------
with tab1:
    st.markdown("### 🔍 Évaluation de Projet")
    st.markdown("Renseignez les coordonnées GPS de votre aménagement ainsi que sa description technique. L'agent effectuera une analyse spatiale avec PostGIS et recherchera les lois applicables avec FAISS.")
    
    # Input panel
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("#### 📍 Paramètres de Localisation")
        lat_val = st.number_input(
            "Latitude du projet",
            value=st.session_state.lat,
            format="%.6f",
            help="Coordonnée géographique de latitude (Y)."
        )
        lon_val = st.number_input(
            "Longitude du projet",
            value=st.session_state.lon,
            format="%.6f",
            help="Coordonnée géographique de longitude (X)."
        )
        
        # Sync values back to session state
        st.session_state.lat = lat_val
        st.session_state.lon = lon_val
        
    with col2:
        st.markdown("#### 📝 Description Technique & Objectifs")
        q_val = st.text_area(
            "Décrivez les activités du projet, son ampleur et ses impacts prévisibles :",
            value=st.session_state.question,
            height=150,
            help="Ces informations seront analysées sémantiquement par l'agent par rapport aux décrets environnementaux."
        )
        st.session_state.question = q_val

    st.markdown("---")
    
    if st.button("🚀 Lancer l'Analyse Expert", type="primary", use_container_width=True):
        with st.spinner("Exécution de l'agent en cours..."):
            try:
                # Load agent based on provider
                executor = load_cached_agent(provider)
                
                # Input representation for the agent
                full_input = f"""
Latitude: {lat_val}
Longitude: {lon_val}
Question: {q_val}
"""
                
                start_time = time.time()
                # Run executor and get intermediate steps
                response = executor.invoke({"input": full_input})
                elapsed = time.time() - start_time
                
                # Show thoughts block
                st.markdown("### 🕵️ Processus de Réflexion de l'Agent")
                steps = response.get("intermediate_steps", [])
                
                if steps:
                    for i, (action, observation) in enumerate(steps):
                        with st.expander(f"Étape {i+1} : Outil '{action.tool}' appelé", expanded=True):
                            if hasattr(action, "log") and action.log:
                                st.markdown("**Pensée interne de l'agent :**")
                                st.markdown(f"<div class='agent-log-step'>{action.log}</div>", unsafe_allow_html=True)
                            
                            st.markdown(f"**Paramètres de l'outil :** `{action.tool_input}`")
                            
                            st.markdown("**Résultat renvoyé par l'outil :**")
                            st.markdown(f"<div class='agent-log-output'>{observation}</div>", unsafe_allow_html=True)
                else:
                    st.info("L'agent a répondu directement à partir de ses connaissances, aucun outil n'a été jugé nécessaire.")
                
                # Output Report Card
                st.markdown("---")
                with st.container(border=True):
                    st.markdown(response['output'])
                st.write("")
                # Download Button for the report
                st.download_button(
                    label="📥 Télécharger le rapport (.md)",
                    data=response["output"],
                    file_name=f"rapport_conformite_gps_{lat_val}_{lon_val}.md",
                    mime="text/markdown"
                )
                
            except Exception as e:
                st.error(f"Erreur d'exécution de l'agent : {e}")
                st.info("💡 Suggestion : Vérifiez l'état des dépendances dans l'onglet 'Santé du Système'. Si le modèle local Ollama n'est pas actif, essayez le fournisseur 'openrouter'.")

# ----------------------------------------------------
# 🗺️ Tab 2: Interactive Map (click to set coordinates)
# ----------------------------------------------------
with tab2:
    st.markdown("### 🗺️ Carte Interactive – Cliquez pour sélectionner une localisation")
    st.info("👇 Cliquez n'importe où sur la carte de la Tunisie pour définir les coordonnées du projet. Les valeurs seront automatiquement injectées dans l'agent.")

    # Build Folium map centered on Tunisia with bounds restricted to Tunisia
    m = folium.Map(
        location=[33.8869, 9.5375],  # Tunisia center
        zoom_start=7,
        min_zoom=6,
        max_bounds=True,
        min_lat=30.0,
        max_lat=37.5,
        min_lon=7.5,
        max_lon=12.0,
        tiles="OpenStreetMap"
    )


    # Draw current marker on the map
    folium.Marker(
        location=[st.session_state.lat, st.session_state.lon],
        tooltip=f"📍 Position actuelle ({st.session_state.lat:.5f}, {st.session_state.lon:.5f})",
        popup=folium.Popup(
            f"<b>🏭 Projet</b><br>Lat: {st.session_state.lat:.6f}<br>Lon: {st.session_state.lon:.6f}",
            max_width=200
        ),
        icon=folium.Icon(color="red", icon="map-marker", prefix="fa")
    ).add_to(m)

    # Draw a red circle around the selected point
    folium.Circle(
        radius=1000,
        location=[st.session_state.lat, st.session_state.lon],
        color="#e74c3c",
        fill=True,
        fill_color="#e74c3c",
        fill_opacity=0.15
    ).add_to(m)

    # Render interactive map and capture click events
    map_output = st_folium(
        m,
        width="100%",
        height=520,
        returned_objects=["last_clicked"]
    )

    # Handle click on map
    if map_output and map_output.get("last_clicked"):
        clicked_lat = map_output["last_clicked"]["lat"]
        clicked_lng = map_output["last_clicked"]["lng"]

        st.session_state.lat = round(clicked_lat, 6)
        st.session_state.lon = round(clicked_lng, 6)

        st.success(f"✅ Coordonnées sélectionnées : Latitude **{st.session_state.lat}**, Longitude **{st.session_state.lon}**")

        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.markdown(f"""
            | Paramètre | Valeur |
            |---|---|
            | 🗺️ Latitude | `{st.session_state.lat}` |
            | 🗺️ Longitude | `{st.session_state.lon}` |
            """)
        with col_b:
            if st.button("🤖 Utiliser ces coordonnées pour l'analyse", use_container_width=True, type="primary"):
                st.rerun()
    else:
        # Show current selection
        st.markdown("#### 📌 Position Courante")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Latitude (GPS – Y)", f"{st.session_state.lat:.6f}")
        with c2:
            st.metric("Longitude (GPS – X)", f"{st.session_state.lon:.6f}")
        st.caption("Cliquez sur la carte pour changer la position.")


# ----------------------------------------------------
# 🧪 Tab 3: Tool Sandbox
# ----------------------------------------------------
with tab3:
    st.markdown("### 🧪 Sandbox & Tests Unitaires des Outils")
    st.markdown("Exécutez et visualisez individuellement les appels aux outils géographiques (PostGIS) et juridiques (RAG sémantique).")
    
    sb_tab1, sb_tab2 = st.tabs([
        "🌲 Requête Spatiale PostGIS",
        "📚 Recherche Sémantique FAISS"
    ])
    
    # Tool 1: PostGIS Test
    with sb_tab1:
        st.subheader("Analyse de zone protégée (Database direct)")
        st.markdown("Détermine si le point de coordonnées GPS intersecte les polygones de la table `protected_areas` de la base Postgres.")
        
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            test_lat = st.number_input("Latitude test", value=st.session_state.lat, format="%.6f", key="sandbox_lat")
        with t_col2:
            test_lon = st.number_input("Longitude test", value=st.session_state.lon, format="%.6f", key="sandbox_lon")
            
        if st.button("Exécuter la vérification spatiale", use_container_width=True):
            with st.spinner("Exécution de ST_Intersects..."):
                res = protected_area_check(test_lat, test_lon)
                
                if res.get("inside_protected_area"):
                    st.markdown(
                        "<div class='status-pill status-err'>🚨 INTERSECT ZONE PROTÉGÉE</div>",
                        unsafe_allow_html=True
                    )
                    st.write("**Nom des zones concernées dans la base de données :**")
                    for area in res.get("areas", []):
                        st.markdown(f"- 🌲 **{area}**")
                else:
                    st.markdown(
                        "<div class='status-pill status-ok'>✅ ZONE COMPATIBLE (HORS ZONE PROTÉGÉE)</div>",
                        unsafe_allow_html=True
                    )
                    st.write("Le point GPS se trouve en dehors des périmètres de protection enregistrés.")
                
                st.markdown("#### Structure JSON brute de sortie :")
                st.json(res)
                
    # Tool 2: RAG / FAISS Test
    with sb_tab2:
        st.subheader("Recherche documentaire juridique sémantique (FAISS)")
        st.markdown("Recherche et ordonne les extraits réglementaires les plus proches sémantiquement dans l'index FAISS vectoriel.")
        
        rag_query = st.text_input("Requête juridique (ex: étude d'impact, déboisement, décret EIE...)", "étude d'impact sur l'environnement")
        k_val = st.slider("Nombre de résultats pertinents à afficher (K)", 1, 10, 3)
        
        if st.button("Lancer la recherche sémantique", use_container_width=True):
            with st.spinner("Recherche vectorielle en cours..."):
                try:
                    results = retrieve(rag_query, k=k_val)
                    st.success(f"{len(results)} extraits juridiques pertinents récupérés :")
                    
                    for idx, doc in enumerate(results):
                        # Convert score to a readable distance status
                        score_desc = f"Distance L2 : {doc['score']:.4f}"
                        with st.expander(f"Extrait {idx + 1} - Source: {doc['source']} ({score_desc})", expanded=(idx == 0)):
                            st.write(doc['content'])
                            st.caption(f"Source originale : {doc['source']}")
                except Exception as e:
                    st.error(f"Une erreur s'est produite lors de la recherche vectorielle : {e}")

# ----------------------------------------------------
# 🏥 Tab 4: System Health Check
# ----------------------------------------------------
with tab4:
    st.markdown("### 🏥 Diagnostic & Statut du Système")
    st.markdown("Vérifiez la connectivité des différentes briques d'infrastructure requises pour faire fonctionner le système Geo-RAG.")
    
    if st.button("🔄 Lancer le Diagnostic Global", use_container_width=True):
        col_db, col_ol, col_or, col_fa = st.columns(4)
        
        # PostgreSQL Health Card
        with col_db:
            st.markdown("#### 🐘 Base PostGIS")
            db_ok, db_msg = check_postgres()
            if db_ok:
                st.markdown("<div class='status-pill status-ok'>✓ ACTIVE</div>", unsafe_allow_html=True)
                st.success("PostgreSQL / PostGIS")
                st.caption(db_msg)
            else:
                st.markdown("<div class='status-pill status-err'>✗ ERREUR</div>", unsafe_allow_html=True)
                st.error("PostgreSQL / PostGIS")
                st.caption(db_msg)
                
        # Ollama Health Card
        with col_ol:
            st.markdown("#### 🦙 Ollama Local")
            ol_ok, ol_msg = check_ollama()
            if ol_ok:
                st.markdown("<div class='status-pill status-ok'>✓ DISPONIBLE</div>", unsafe_allow_html=True)
                st.success("Service Ollama")
                st.caption(ol_msg)
            else:
                st.markdown("<div class='status-pill status-err'>✗ HORSLIGNE</div>", unsafe_allow_html=True)
                st.error("Service Ollama")
                st.caption(ol_msg)
                
        # OpenRouter Health Card
        with col_or:
            st.markdown("#### 🌐 OpenRouter Cloud")
            or_ok, or_msg = check_openrouter()
            if or_ok:
                st.markdown("<div class='status-pill status-ok'>✓ CONNECTÉ</div>", unsafe_allow_html=True)
                st.success("OpenRouter API")
                st.caption(or_msg)
            else:
                st.markdown("<div class='status-pill status-warning'>! INACTIF</div>", unsafe_allow_html=True)
                st.warning("OpenRouter API")
                st.caption(or_msg)
                
        # FAISS database Health Card
        with col_fa:
            st.markdown("#### 📂 Index Vectoriel")
            fa_ok, fa_msg = check_faiss()
            if fa_ok:
                st.markdown("<div class='status-pill status-ok'>✓ CHARGÉ</div>", unsafe_allow_html=True)
                st.success("Index FAISS (RAG)")
                st.caption(fa_msg)
            else:
                st.markdown("<div class='status-pill status-err'>✗ MANQUANT</div>", unsafe_allow_html=True)
                st.error("Index FAISS (RAG)")
                st.caption(fa_msg)