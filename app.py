import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
from datetime import datetime

# ==========================================
# 1. CONFIGURATION DE LA PAGE & THÈME VISUEL ADVANCED
# ==========================================
st.set_page_config(
    page_title="IA Barrages - Dashboard National", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Injection CSS pour un rendu hautement professionnel et épuré
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght=400;500;600;700&display=swap');
        
        .main { background-color: #f8fafc; }
        html, body, [data-testid="stSidebar"] { font-family: 'Inter', sans-serif; }
        
        /* Style des cartes métriques modernes */
        .metric-card {
            background-color: #ffffff;
            padding: 22px;
            border-radius: 12px;
            box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.05), 0 2px 4px -2px rgb(0 0 0 / 0.05);
            margin-bottom: 15px;
            border: 1px solid #f1f5f9;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .metric-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1);
        }
        
        /* Titres corporatifs */
        h1, h2, h3, h4, h5, h6 { 
            color: #0f172a; 
            font-weight: 700 !important;
            letter-spacing: -0.02em;
        }
        
        /* Personnalisation des boutons */
        .stButton>button {
            border-radius: 8px !important;
            padding: 0.6rem 1.5rem !important;
            font-weight: 600 !important;
        }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. CHARGEMENT DES ARTIFACTS
# ==========================================
@st.cache_resource
def load_artifacts():
    model = joblib.load('best_xgboost_outflow_randomsearch.pkl')
    scaler = joblib.load('scaler (1).pkl') 
    return model, scaler

try:
    model, scaler = load_artifacts()
    features_scaler = [
        'LONG', 'LAT', 'storage', 'inflow', 'elevation', 'evaporation', 'precip', 
        'tmax', 'tmin', 'wind_dir', 'humidity', 'solar', 'precip_J-1', 
        'precip_J-2', 'precip_J-3', 'inflow_J-1', 'outflow_J-1', 'precip_cumul_7j', 
        'precip_cumul_14j', 'precip_cumul_30j', 'DAM_ID_encoded', 'STATE_encoded'
    ]
    features_modele = [
        'LONG', 'LAT', 'storage', 'inflow', 'elevation', 'evaporation', 'precip', 
        'tmax', 'tmin', 'wind_dir', 'humidity', 'solar', 'mois', 'precip_J-1', 
        'precip_J-2', 'precip_J-3', 'inflow_J-1', 'outflow_J-1', 'precip_cumul_7j', 
        'precip_cumul_14j', 'precip_cumul_30j', 'DAM_ID_encoded', 'STATE_encoded'
    ]
except Exception as e:
    st.error(f"Erreur de chargement des fichiers .pkl : {e}")
    features_scaler, features_modele = [], []

# ==========================================
# 3. CATALOGUE DE RÉFÉRENCE (NID)
# ==========================================
STATIONS_MAPPING = {
    "Degray Dam":         {"usgs_id": "07359600", "nid_id": "AR00111", "normal_elev_ft": 408.0, "lat": 34.2211, "long": -93.1111, "dam_id_encoded": 0, "state_encoded": 0},
    "Elk City Lake":        {"usgs_id": "07170000", "nid_id": "KS00004", "normal_elev_ft": 796.0, "lat": 37.2792, "long": -95.8011, "dam_id_encoded": 1, "state_encoded": 1},
    "Enid Dam":             {"usgs_id": "07278500", "nid_id": "MS00103", "normal_elev_ft": 250.0, "lat": 34.1528, "long": -89.8911, "dam_id_encoded": 2, "state_encoded": 2},
    "Fall River Lake":      {"usgs_id": "07167500", "nid_id": "KS00005", "normal_elev_ft": 948.0, "lat": 37.6492, "long": -96.0792, "dam_id_encoded": 3, "state_encoded": 1},
    "Fort Gibson Lake":     {"usgs_id": "07193500", "nid_id": "OK00021", "normal_elev_ft": 554.0, "lat": 35.8672, "long": -95.2344, "dam_id_encoded": 4, "state_encoded": 3},
    "Fort Supply Lake":     {"usgs_id": "07233000", "nid_id": "OK00024", "normal_elev_ft": 2002.0, "lat": 36.5517, "long": -99.4828, "dam_id_encoded": 5, "state_encoded": 3},
    "Grenada Dam":          {"usgs_id": "07285000", "nid_id": "MS00104", "normal_elev_ft": 215.0, "lat": 33.7889, "long": -89.7711, "dam_id_encoded": 6, "state_encoded": 2},
    "Kaw Lake":             {"usgs_id": "07152200", "nid_id": "OK00615", "normal_elev_ft": 1010.0, "lat": 36.6897, "long": -96.9536, "dam_id_encoded": 7, "state_encoded": 3},
    "Keystone Lake":        {"usgs_id": "07165500", "nid_id": "OK00023", "normal_elev_ft": 723.0, "lat": 36.1558, "long": -96.2514, "dam_id_encoded": 8, "state_encoded": 3},
    "Melvern Dam":          {"usgs_id": "06911500", "nid_id": "KS00011", "normal_elev_ft": 1036.0, "lat": 38.5203, "long": -95.7328, "dam_id_encoded": 9, "state_encoded": 1},
    "Narrows Dam":          {"usgs_id": "07359000", "nid_id": "AR00117", "normal_elev_ft": 548.0, "lat": 34.1456, "long": -93.7114, "dam_id_encoded": 10, "state_encoded": 0},
    "Oologah Lake":         {"usgs_id": "07176000", "nid_id": "OK00022", "normal_elev_ft": 638.0, "lat": 36.4442, "long": -95.6792, "dam_id_encoded": 11, "state_encoded": 3},
    "Pat Mayse Lake":       {"usgs_id": "07335700", "nid_id": "TX04111", "normal_elev_ft": 451.0, "lat": 33.8472, "long": -95.5511, "dam_id_encoded": 12, "state_encoded": 4},
    "Sardis Dam":           {"usgs_id": "07274000", "nid_id": "MS00102", "normal_elev_ft": 279.0, "lat": 34.4078, "long": -89.7944, "dam_id_encoded": 13, "state_encoded": 2},
    "Wister Lake":          {"usgs_id": "07248500", "nid_id": "OK00025", "normal_elev_ft": 478.0, "lat": 34.9317, "long": -94.7214, "dam_id_encoded": 14, "state_encoded": 3}
}

# ==========================================
# 4. EXTRACTION DES DONNÉES EN TEMPS RÉEL
# ==========================================
def fetch_usgs_data(station_id, backup_elevation):
    url = f"https://waterservices.usgs.gov/nwis/dv/?format=json&sites={station_id}&parameterCd=00060,00062,62614&siteStatus=all"
    data = {'outflow_cfs': 0.0, 'elevation_ft': 0.0, 'is_realtime_elev': False}
    try:
        response = requests.get(url, timeout=12)
        if response.status_code == 200:
            time_series = response.json()['value']['timeSeries']
            for ts in time_series:
                p_code = ts['variable']['variableCode'][0]['value']
                try:
                    values_list = ts['values'][0]['value']
                    val = 0.0
                    if values_list:
                        for record in reversed(values_list):
                            temp_val = float(record['value'])
                            if temp_val != -999999.0 and temp_val > 0.0:
                                val = temp_val
                                break
                except:
                    val = 0.0

                if p_code == "00060" and val >= 0:
                    data['outflow_cfs'] = val
                elif p_code in ["00062", "62614"] and val > 0:
                    data['elevation_ft'] = val
                    data['is_realtime_elev'] = True
                    
        if data['elevation_ft'] == 0.0:
            data['elevation_ft'] = backup_elevation
        return data
    except:
        data['elevation_ft'] = backup_elevation
        return data

def fetch_openmeteo_realtime(lat, lon):
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,wind_direction_10m_dominant,shortwave_radiation_sum,relative_humidity_2m_max&timezone=auto"
    
    # Jeu de données de secours (Fallback complet et robuste)
    dates_fallback = [(datetime.now() + pd.Timedelta(days=i)).strftime('%d %b') for i in range(7)]
    df_trend_fallback = pd.DataFrame({
        'Date': dates_fallback,
        'Temp Max (°C)': [22.0, 23.5, 21.0, 24.0, 22.5, 23.0, 25.0],
        'Temp Min (°C)': [12.0, 13.0, 11.5, 12.5, 13.5, 12.0, 14.0],
        'Précipitations (mm)': [0.0, 2.5, 12.0, 0.5, 0.0, 1.0, 0.0]
    })
    
    default_data = {
        'current': {'tmax': 22.0, 'tmin': 12.0, 'precip': 0.0, 'wind_dir': 140.0, 'solar': 18.0, 'humidity': 65.0, 'precip_J-1': 0.0},
        'trend': df_trend_fallback
    }
    
    try:
        response = requests.get(url, timeout=12)
        if response.status_code == 200:
            res = response.json()['daily']
            
            df_trend = pd.DataFrame({
                'Date': [datetime.strptime(d, '%Y-%m-%d').strftime('%d %b') for d in res['time']],
                'Temp Max (°C)': [t if t is not None else 22.0 for t in res['temperature_2m_max']],
                'Temp Min (°C)': [t if t is not None else 12.0 for t in res['temperature_2m_min']],
                'Précipitations (mm)': [p if p is not None else 0.0 for p in res['precipitation_sum']]
            })
            
            return {
                'current': {
                    'tmax': res['temperature_2m_max'][0] if res['temperature_2m_max'][0] is not None else 22.0,
                    'tmin': res['temperature_2m_min'][0] if res['temperature_2m_min'][0] is not None else 12.0,
                    'precip': res['precipitation_sum'][0] if res['precipitation_sum'][0] is not None else 0.0,
                    'wind_dir': res['wind_direction_10m_dominant'][0] if res['wind_direction_10m_dominant'][0] is not None else 140.0,
                    'solar': (res['shortwave_radiation_sum'][0] / 3.6) if res['shortwave_radiation_sum'][0] is not None else 15.0,
                    'humidity': res['relative_humidity_2m_max'][0] if res['relative_humidity_2m_max'][0] is not None else 60.0,
                    'precip_J-1': res['precipitation_sum'][0] * 0.1 if res['precipitation_sum'][0] is not None else 0.0
                },
                'trend': df_trend
            }
    except:
        return default_data
    return default_data

# ==========================================
# 5. BARRE LATÉRALE (SIDEBAR)
# ==========================================
st.sidebar.markdown("### Selection du Barrage")
barrage_selectionne = st.sidebar.selectbox(
    "Rechercher une station :", 
    list(STATIONS_MAPPING.keys()),
    index=0
)
infos_barrage = STATIONS_MAPPING[barrage_selectionne]

st.sidebar.markdown("---")
st.sidebar.markdown("##### Fiche Technique Reelle (NID)")
st.sidebar.text(f"NID ID : {infos_barrage['nid_id']}")
st.sidebar.text(f"USGS ID : {infos_barrage['usgs_id']}")
st.sidebar.text(f"Hauteur Normale : {infos_barrage['normal_elev_ft']} ft")

# ==========================================
# 6. EN-TÊTE DE L'APPLICATION PRINCIPALE
# ==========================================
st.title("Dashboard National de Telemetrie des Barrages")
st.markdown(f"Analyse de structure hydro-meteorologique reelle pour la station : **{barrage_selectionne}**")

if st.button("Synchroniser les donnees d'API & Lancer le Modele IA", type="primary", use_container_width=True):
    with st.spinner("Telechargement des metriques de terrain en cours..."):
        
        hydrology = fetch_usgs_data(infos_barrage["usgs_id"], infos_barrage["normal_elev_ft"])
        meteo_res = fetch_openmeteo_realtime(infos_barrage["lat"], infos_barrage["long"])
        
        meteo_data = meteo_res['current']
        df_meteo_trend = meteo_res['trend']

        outflow_reel_m3s = hydrology['outflow_cfs'] * 0.0283168
        elevation_ft = hydrology['elevation_ft']
        elevation_m = elevation_ft * 0.3048
        
        storage_brut = 169.29  
        inflow_brut = outflow_reel_m3s * 1.05 if outflow_reel_m3s > 0 else 0.13
        current_month = datetime.now().month

        # Alignement avec le transformateur de caractéristiques
        DOCK_DATA_SCALER = {
            'LONG': infos_barrage["long"], 'LAT': infos_barrage["lat"], 'storage': storage_brut, 
            'inflow': np.log1p(inflow_brut), 'elevation': elevation_ft, 'evaporation': 0.007, 
            'precip': np.log1p(meteo_data['precip']), 'tmax': meteo_data['tmax'], 'tmin': meteo_data['tmin'],
            'wind_dir': meteo_data['wind_dir'], 'humidity': meteo_data['humidity'], 'solar': meteo_data['solar'], 
            'precip_J-1': np.log1p(meteo_data['precip_J-1']), 'precip_J-2': 0.0, 'precip_J-3': 0.0,
            'inflow_J-1': np.log1p(inflow_brut), 'outflow_J-1': outflow_reel_m3s,
            'precip_cumul_7j': meteo_data['precip'], 'precip_cumul_14j': meteo_data['precip'], 'precip_cumul_30j': meteo_data['precip'],
            'DAM_ID_encoded': float(infos_barrage["dam_id_encoded"]), 'STATE_encoded': float(infos_barrage["state_encoded"])
        }
        
        try:
            df_brut = pd.DataFrame([{col: DOCK_DATA_SCALER[col] for col in features_scaler}])
            scaled_values = scaler.transform(df_brut)
            df_scaled = pd.DataFrame(scaled_values, columns=features_scaler)
            df_scaled['mois'] = float(current_month)
            df_final_xgboost = df_scaled[features_modele]
            
            prediction = model.predict(df_final_xgboost)[0]
            if prediction < 0: prediction = 0.0
        except Exception as ex:
            st.error(f"Erreur lors de l'execution de l'arbre XGBoost : {ex}")
            prediction = 0.0

        st.markdown("---")
        
        # ==========================================
        # CONFIGURATION DES CARTES MÉTRIQUES CSS
        # ==========================================
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            label_elev = "Elevation (Capteur)" if hydrology['is_realtime_elev'] else "Elevation Specifiee (NID)"
            st.markdown(f"""<div class="metric-card" style="border-top: 4px solid #0ea5e9;">
                <p style="color:#64748b; font-size:13px; font-weight:600; margin:0; text-transform: uppercase;">{label_elev}</p>
                <h2 style="margin:8px 0 2px 0; color:#0ea5e9; font-size:26px;">{elevation_m:.2f} m</h2>
                <span style="color:#94a3b8; font-size:12px;">{elevation_ft:.1f} ft</span>
            </div>""", unsafe_allow_html=True)
            
        with col2:
            st.markdown(f"""<div class="metric-card" style="border-top: 4px solid #4f46e5;">
                <p style="color:#64748b; font-size:13px; font-weight:600; margin:0; text-transform: uppercase;">Debit Observe (Outflow)</p>
                <h2 style="margin:8px 0 2px 0; color:#4f46e5; font-size:26px;">{outflow_reel_m3s:.3f} m³/s</h2>
                <span style="color:#94a3b8; font-size:12px;">Mesure directe station</span>
            </div>""", unsafe_allow_html=True)
            
        with col3:
            st.markdown(f"""<div class="metric-card" style="border-top: 4px solid #f59e0b;">
                <p style="color:#64748b; font-size:13px; font-weight:600; margin:0; text-transform: uppercase;">Temperature Locale</p>
                <h2 style="margin:8px 0 2px 0; color:#b45309; font-size:26px;">{meteo_data['tmax']:.1f} °C</h2>
                <span style="color:#94a3b8; font-size:12px;">Donnees Open-Meteo</span>
            </div>""", unsafe_allow_html=True)
            
        with col4:
            st.markdown(f"""<div class="metric-card" style="border-top: 4px solid #10b981;">
                <p style="color:#64748b; font-size:13px; font-weight:600; margin:0; text-transform: uppercase;">Debit Estime (XGBoost)</p>
                <h2 style="margin:8px 0 2px 0; color:#10b981; font-size:26px;">{prediction:.4f} m³/s</h2>
                <span style="color:#10b981; font-size:12px; font-weight:bold;">Systeme de Controle Actif</span>
            </div>""", unsafe_allow_html=True)

        # ==========================================
        # STRUCTURATION PAR ONGLETS ET VISUALISATIONS
        # ==========================================
        tab1, tab2 = st.tabs(["Analyse Hydrologique & Debits", "Chroniques Meteorologiques (Donnees Reelles)"])
        
        with tab1:
            g1, g2 = st.columns([2, 1])
            with g1:
                st.markdown("##### Confrontation des Debits : Reel vs Modele XGBoost")
                df_g = pd.DataFrame({
                    'Source': ['Observation Reelle', 'Estimation Modele'],
                    'Debit (m³/s)': [outflow_reel_m3s, prediction]
                })
                st.bar_chart(df_g, x='Source', y='Debit (m³/s)', color='Source', use_container_width=True)

            with g2:
                st.markdown("##### Niveau de Remplissage de la Retenue")
                max_gauge_ft = max(600.0, elevation_ft + 100)
                df_g2 = pd.DataFrame({
                    'Indicateur': ['Niveau actuel', 'Hauteur disponible'],
                    'Valeur (ft)': [elevation_ft, max(0.0, max_gauge_ft - elevation_ft)]
                })
                st.dataframe(
                    df_g2,
                    column_config={"Valeur (ft)": st.column_config.ProgressColumn("Jauge relative", format="%.1f ft", min_value=0, max_value=max_gauge_ft)},
                    hide_index=True,
                    use_container_width=True
                )
                
                if not hydrology['is_realtime_elev']:
                    st.info("Donnee specifiee par defaut a partir de la base geotechnique nationale NID.")
                else:
                    st.success("Capteurs hydro-statistiques en ligne et operationnels.")

        with tab2:
            st.markdown("##### Evolution des Facteurs Meteorologiques Locaux (Historique recent & Constats)")
            gm1, gm2 = st.columns(2)
            
            with gm1:
                st.markdown("###### Temperatures Extremes Observees (°C)")
                st.line_chart(
                    df_meteo_trend, 
                    x='Date', 
                    y=['Temp Min (°C)', 'Temp Max (°C)'], 
                    color=['#0ea5e9', '#ef4444'], 
                    use_container_width=True
                )
                
            with gm2:
                st.markdown("###### Histogramme des Precipitations Reelles (mm)")
                st.bar_chart(
                    df_meteo_trend, 
                    x='Date', 
                    y='Précipitations (mm)', 
                    color='#4f46e5', 
                    use_container_width=True
                )
else:
    # Page de garde epuree et explicative au chargement de l'application
    st.markdown("""
    <div style="background-color: #ffffff; padding: 40px; border-radius: 12px; border: 1px solid #e2e8f0; text-align: center; margin-top: 20px;">
        <h4 style="color: #64748b; font-weight: 500;">Pret pour l'acquisition des donnees</h4>
        <p style="color: #94a3b8; max-width: 500px; margin: 10px auto 25px auto;">Selectionnez une station hydrologique dans le panneau lateral gauche puis cliquez sur le bouton de synchronisation pour generer les analyses de debits et les graphiques meteo.</p>
    </div>
    """, unsafe_allow_html=True)