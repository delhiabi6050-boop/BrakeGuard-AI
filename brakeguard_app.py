
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="BrakeGuard AI",
    page_icon="🔧",
    layout="wide"
)

DOSSIER = Path(__file__).parent

FICHIER_METADATA = DOSSIER / "brakeguard_metadata.joblib"
FICHIER_MODELES = DOSSIER / "brakeguard_artifacts.joblib"


# =========================================================
# 2. DESIGN
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #F3F7FA;
    color: #263445;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    background-color: #142941;
}

[data-testid="stSidebar"] * {
    color: #F5F7FA;
}

[data-testid="stSidebar"] h1 {
    font-size: 27px;
    font-weight: 750;
}

h1 {
    color: #142941;
    font-weight: 800;
}

h2, h3 {
    color: #183B56;
    font-weight: 700;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E1E8EF;
    box-shadow: 0 3px 12px rgba(20, 41, 65, 0.05);
}

[data-testid="stMetricValue"] {
    color: #155E59;
    font-weight: 750;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #155E59;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 12px 22px;
    font-weight: 650;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #104A46;
    color: white;
}

hr {
    border-color: #DCE5EC;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. CHARGEMENT DES FICHIERS
# =========================================================

FEATURE_COLUMNS = []
NUMERIC_FEATURES = []
ARTIFACTS = {}

metadata_disponible = False
erreur_metadata = None

MODELS = None
ERRORS_OOF = None
TOLERANCES = None
BACKGROUND_DATA = None

DEFAULT_THRESHOLD = 70.0
erreur_modeles = None


# ---- Metadonnees du formulaire ----

if FICHIER_METADATA.exists():

    try:
        metadata = joblib.load(FICHIER_METADATA)

        FEATURE_COLUMNS = list(metadata["FEATURE_COLUMNS"])
        NUMERIC_FEATURES = list(metadata["NUMERIC_FEATURES"])
        ARTIFACTS = metadata["ARTIFACTS"]

        metadata_disponible = True

    except Exception as erreur:
        erreur_metadata = str(erreur)


# ---- Modeles, erreurs OOF et reference SHAP ----

if FICHIER_MODELES.exists():

    try:
        model_artifacts = joblib.load(FICHIER_MODELES)

        MODELS = model_artifacts["models"]

        ERRORS_OOF = model_artifacts["errors_oof"].copy()

        TOLERANCES = model_artifacts["tolerances"]

        DEFAULT_THRESHOLD = float(
            model_artifacts.get("decision_threshold", 70.0)
        )

        BACKGROUND_DATA = model_artifacts.get("background_data")

        # Verification des modeles
        for target in [
            "DTV_Final_um",
            "Lateral_Runout_Final_um"
        ]:
            if target not in MODELS:
                raise KeyError(f"Modele absent : {target}")

        # Verification des erreurs
        colonnes_oof = [
            "DTV_Final_um_Erreur_OOF",
            "Lateral_Runout_Final_um_Erreur_OOF"
        ]

        for col in colonnes_oof:
            if col not in ERRORS_OOF.columns:
                raise KeyError(f"Colonne OOF absente : {col}")

        ERRORS_OOF = ERRORS_OOF[colonnes_oof].dropna()

        if ERRORS_OOF.empty:
            raise ValueError("Aucune erreur OOF disponible.")

        # Verification des tolerances
        if (
            "DTV_Final_um" not in TOLERANCES
            or "Lateral_Runout_Final_um" not in TOLERANCES
        ):
            raise KeyError("Tolérances incomplètes.")

    except Exception as erreur:

        MODELS = None
        ERRORS_OOF = None
        TOLERANCES = None
        BACKGROUND_DATA = None

        erreur_modeles = str(erreur)


# =========================================================
# 4. ETAT DE LA SESSION
# =========================================================

if "historique" not in st.session_state:
    st.session_state["historique"] = []

if "analyse_lancee" not in st.session_state:
    st.session_state["analyse_lancee"] = False

if "X_disque" not in st.session_state:
    st.session_state["X_disque"] = None

if "resultats_actuels" not in st.session_state:
    st.session_state["resultats_actuels"] = None

if "diagnostic_actuel" not in st.session_state:
    st.session_state["diagnostic_actuel"] = None


# =========================================================
# 5. CLASSIFICATION DES VARIABLES
# =========================================================

def categorie_feature(feature):

    f = feature.lower()

    if any(x in f for x in [
        "silicon", "sulfur", "phosphorus",
        "hardness", "material", "grade"
    ]):
        return "Matière première"

    elif any(x in f for x in [
        "roughturn", "toolwear", "toolcycles",
        "spindlespeed", "cuttingspeed"
    ]):
        return "Paramètres d'usinage grossier"

    elif any(x in f for x in [
        "thickness", "runout", "flatness",
        "roughness", "hub_bore"
    ]):
        return "Mesures intermédiaires"

    elif any(x in f for x in [
        "coolant", "clamping"
    ]):
        return "Refroidissement et bridage"

    elif any(x in f for x in [
        "grindingwheel", "grinding_coolant"
    ]):
        return "Données de meule"

    elif "finish" in f:
        return "Consignes prévues de finition"

    else:
        return "Autres paramètres"


# =========================================================
# 6. PREDICTION ET PROBABILITES
# =========================================================

def calculer_resultats(X_disque):

    if MODELS is None or ERRORS_OOF is None:
        raise RuntimeError("Les modèles ne sont pas disponibles.")

    if TOLERANCES is None:
        raise RuntimeError("Les tolérances ne sont pas disponibles.")

    X_disque = X_disque[FEATURE_COLUMNS]

    # Predictions finales
    prediction_dtv = float(
        MODELS["DTV_Final_um"].predict(X_disque)[0]
    )

    prediction_runout = float(
        MODELS["Lateral_Runout_Final_um"].predict(X_disque)[0]
    )

    # Erreurs OOF appariees
    err_dtv = ERRORS_OOF[
        "DTV_Final_um_Erreur_OOF"
    ].to_numpy()

    err_runout = ERRORS_OOF[
        "Lateral_Runout_Final_um_Erreur_OOF"
    ].to_numpy()

    # Distribution empirique des valeurs finales possibles
    dtv_simule = prediction_dtv + err_dtv
    runout_simule = prediction_runout + err_runout

    # Probabilites de conformite
    p_dtv = np.mean(
        dtv_simule <= TOLERANCES["DTV_Final_um"]
    ) * 100

    p_runout = np.mean(
        runout_simule <= TOLERANCES["Lateral_Runout_Final_um"]
    ) * 100

    # Conformite simultanee avec les memes lignes OOF
    conforme_global = (
        (dtv_simule <= TOLERANCES["DTV_Final_um"]) &
        (runout_simule <= TOLERANCES["Lateral_Runout_Final_um"])
    )

    p_global = np.mean(conforme_global) * 100

    # Critere le plus risque
    if p_dtv <= p_runout:
        critere_risque = "DTV"
    else:
        critere_risque = "Faux-rond"

    # Controle des predictions ponctuelles
    prediction_hors_limite = (
        prediction_dtv > TOLERANCES["DTV_Final_um"]
        or
        prediction_runout > TOLERANCES["Lateral_Runout_Final_um"]
    )

    # Decision de precaution
    if (
        p_global < DEFAULT_THRESHOLD
        or prediction_hors_limite
    ):

        decision = "RISQUE DE NON-CONFORMITE"
        statut = "METTRE LA PIECE EN ATTENTE"

    else:

        decision = "CONFORMITE PROBABLE"
        statut = "POURSUITE PROPOSEE VERS LA FINITION"

    return {
        "prediction_dtv": prediction_dtv,
        "prediction_runout": prediction_runout,
        "p_dtv": p_dtv,
        "p_runout": p_runout,
        "p_global": p_global,
        "critere_risque": critere_risque,
        "decision": decision,
        "statut": statut,
        "prediction_hors_limite": prediction_hors_limite
    }


# =========================================================
# 7. PREPARATION DES DONNEES POUR SHAP
# =========================================================

def convertir_dense(data):

    if hasattr(data, "toarray"):
        return data.toarray()

    return np.asarray(data)


def preparer_modele_shap(model, X, background):

    # Les modeles exportes doivent etre des pipelines
    # avec preprocessing avant le dernier estimateur.

    if hasattr(model, "steps") and len(model.steps) >= 2:

        transformer = model[:-1]

        estimateur = model.steps[-1][1]

        X_transforme = transformer.transform(X)

        background_transforme = transformer.transform(background)

        try:
            noms = transformer.get_feature_names_out()

        except Exception:
            noms = [
                f"Variable_{i}"
                for i in range(X_transforme.shape[1])
            ]

    else:

        estimateur = model

        X_transforme = X.copy()

        background_transforme = background.copy()

        noms = list(X.columns)

        if not all(
            pd.api.types.is_numeric_dtype(X_transforme[col])
            for col in X_transforme.columns
        ):
            raise ValueError(
                "Le modele n'est pas un pipeline avec preprocessing. "
                "SHAP ne peut pas transformer les variables categorielles."
            )

        X_transforme = X_transforme.to_numpy(dtype=float)

        background_transforme = background_transforme.to_numpy(dtype=float)

    X_transforme = convertir_dense(X_transforme)

    background_transforme = convertir_dense(background_transforme)

    return (
        estimateur,
        X_transforme,
        background_transforme,
        list(noms)
    )


# =========================================================
# 8. SHAP INDIVIDUEL
# =========================================================

def nom_variable_originale(nom_transforme, features):

    nom = str(nom_transforme).split("__")[-1]

    # Chercher la correspondance la plus longue
    for feature in sorted(features, key=len, reverse=True):

        if (
            nom == feature
            or nom.startswith(feature + "_")
            or feature in nom
        ):
            return feature

    return nom


def calculer_shap_cible(nom_modele, X_disque):

    if not SHAP_AVAILABLE:
        raise RuntimeError(
            "La bibliothèque SHAP n'est pas installée."
        )

    if BACKGROUND_DATA is None:
        raise RuntimeError(
            "L'échantillon de référence SHAP est absent. "
            "Réexporte les artefacts depuis le Notebook."
        )

    modele = MODELS[nom_modele]

    background = BACKGROUND_DATA[FEATURE_COLUMNS].copy()

    estimateur, X_transforme, background_transforme, noms = (
        preparer_modele_shap(
            modele,
            X_disque,
            background
        )
    )

    # Creer l'explainer
    explainer = shap.Explainer(
        estimateur,
        background_transforme,
        feature_names=noms
    )

    explication = explainer(X_transforme)

    valeurs_shap = np.asarray(explication.values)

    if valeurs_shap.ndim == 3:
        valeurs_shap = valeurs_shap[0, :, 0]

    elif valeurs_shap.ndim == 2:
        valeurs_shap = valeurs_shap[0]

    else:
        valeurs_shap = valeurs_shap.reshape(-1)

    # Regrouper les variables transformees par variable d'origine
    contributions = pd.Series(
        valeurs_shap,
        index=noms
    )

    contributions_originales = {}

    for nom_transforme, valeur in contributions.items():

        original = nom_variable_originale(
            nom_transforme,
            FEATURE_COLUMNS
        )

        contributions_originales[original] = (
            contributions_originales.get(original, 0.0)
            + float(valeur)
        )

    return pd.Series(
        contributions_originales
    ).sort_values(key=lambda s: s.abs(), ascending=False)


def calculer_diagnostic_individuel(X_disque):

    diagnostic = {
        "DTV_Final_um": None,
        "Lateral_Runout_Final_um": None
    }

    erreurs = {}

    for cible in diagnostic:

        try:

            diagnostic[cible] = calculer_shap_cible(
                cible,
                X_disque
            )

        except Exception as erreur:

            erreurs[cible] = str(erreur)

    return diagnostic, erreurs


# =========================================================
# 9. REGLES DE MAINTENANCE ET ACTIONS
# =========================================================

def recommandations_feature(feature):

    f = feature.lower()

    if "fac e_runout" in f or "face_runout" in f:

        return {
            "verification": (
                "Recontrôler le faux-rond après usinage grossier "
                "et vérifier la répétabilité de la mesure."
            ),
            "action": (
                "Inspecter le montage, le centrage, le bridage "
                "et l'état des surfaces de référence."
            )
        }

    elif "thickness" in f:

        return {
            "verification": (
                "Effectuer une nouvelle mesure d'épaisseur "
                "sur plusieurs points du disque."
            ),
            "action": (
                "Vérifier les corrections d'outil, les références "
                "dimensionnelles et l'usure de l'outil."
            )
        }

    elif "toolwear" in f or "toolcycles" in f:

        return {
            "verification": (
                "Contrôler l'usure réelle de l'outil et son compteur "
                "de cycles."
            ),
            "action": (
                "Inspecter l'arête de coupe et remplacer l'outil "
                "si sa limite d'usure validée est atteinte."
            )
        }

    elif "grindingwheel" in f:

        return {
            "verification": (
                "Vérifier l'identification de la meule et les cycles "
                "depuis son dernier dressage."
            ),
            "action": (
                "Inspecter l'état de la meule et programmer son "
                "dressage conformément à la procédure."
            )
        }

    elif "coolant" in f:

        return {
            "verification": (
                "Contrôler la température, le débit et la concentration "
                "du liquide de refroidissement."
            ),
            "action": (
                "Inspecter la pompe, les filtres, les buses "
                "et le circuit de refroidissement."
            )
        }

    elif "clamping" in f:

        return {
            "verification": (
                "Vérifier la force de bridage et la répétabilité "
                "du montage."
            ),
            "action": (
                "Inspecter le dispositif de serrage et vérifier "
                "son étalonnage."
            )
        }

    elif "finish_feed" in f or "finish_spindle" in f:

        return {
            "verification": (
                "Vérifier les consignes de finition prévues "
                "et leur cohérence avec la gamme validée."
            ),
            "action": (
                "Contrôler le programme et les réglages de la machine. "
                "Ne modifier les consignes qu'après validation."
            )
        }

    elif "hardness" in f or "silicon" in f or "sulfur" in f:

        return {
            "verification": (
                "Vérifier les résultats de contrôle matière "
                "et la traçabilité du lot."
            ),
            "action": (
                "Comparer les caractéristiques du matériau "
                "aux exigences du cahier des charges."
            )
        }

    elif "roughness" in f:

        return {
            "verification": (
                "Contrôler la rugosité et la répétabilité de la mesure."
            ),
            "action": (
                "Inspecter l'état de l'outil, les vibrations "
                "et les conditions d'usinage."
            )
        }

    else:

        return {
            "verification": (
                "Contrôler la valeur réelle de ce paramètre "
                "et vérifier sa mesure."
            ),
            "action": (
                "Comparer le paramètre à sa plage opératoire validée "
                "et inspecter l'équipement associé."
            )
        }


# =========================================================
# 10. AFFICHAGE DES RESULTATS
# =========================================================

def afficher_resultats(resultats, diagnostic, erreurs_shap, X_disque):

    st.markdown("---")

    st.title("Résultats de l'analyse BrakeGuard AI")

    # -----------------------------------------
    # PREDICTIONS
    # -----------------------------------------

    st.subheader("1. Prédiction de la qualité après finition")

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "DTV final prédit",
            f"{resultats['prediction_dtv']:.2f} µm"
        )

        st.caption(
            f"Tolérance prototype : ≤ "
            f"{TOLERANCES['DTV_Final_um']} µm"
        )

    with c2:

        st.metric(
            "Faux-rond final prédit",
            f"{resultats['prediction_runout']:.2f} µm"
        )

        st.caption(
            f"Tolérance prototype : ≤ "
            f"{TOLERANCES['Lateral_Runout_Final_um']} µm"
        )

    st.markdown("---")

    # -----------------------------------------
    # PROBABILITES
    # -----------------------------------------

    st.subheader("2. Probabilités de conformité")

    p1, p2, p3 = st.columns(3)

    with p1:

        st.metric(
            "Probabilité DTV conforme",
            f"{resultats['p_dtv']:.2f} %"
        )

    with p2:

        st.metric(
            "Probabilité faux-rond conforme",
            f"{resultats['p_runout']:.2f} %"
        )

    with p3:

        st.metric(
            "Probabilité globale",
            f"{resultats['p_global']:.2f} %"
        )

    st.progress(
        int(np.clip(round(resultats["p_global"]), 0, 100)),
        text=(
            f"Conformité simultanée estimée : "
            f"{resultats['p_global']:.2f} %"
        )
    )

    st.caption(
        "Probabilités empiriques calculées à partir des erreurs OOF "
        "appariées. Elles ne constituent pas une garantie de conformité."
    )

    st.markdown("---")

    # -----------------------------------------
    # DECISION ET ALARME
    # -----------------------------------------

    st.subheader("3. Décision qualité")

    st.metric(
        "Seuil de décision du prototype",
        f"{DEFAULT_THRESHOLD:.0f} %"
    )

    if resultats["decision"] == "RISQUE DE NON-CONFORMITE":

        st.error("""
        🚨 ALERTE QUALITÉ — RISQUE DE NON-CONFORMITÉ

        NE PAS TRANSMETTRE CE DISQUE À L'OPÉRATION DE FINITION.

        Mettre la pièce en attente, identifier le lot et prévenir
        les responsables qualité et maintenance.
        """)

        st.warning(
            f"Critère le plus risqué : {resultats['critere_risque']}. "
            "Appliquer la procédure de réaction qualité. "
            "Une répétition de défauts doit être traitée selon "
            "la procédure d'arrêt du poste ou de la ligne."
        )

    else:

        st.success("""
        ✅ CONFORMITÉ PROBABLE

        La poursuite vers la finition est proposée, sous réserve
        des contrôles habituels et de la validation de l'opérateur.
        """)

    st.markdown("---")

    # -----------------------------------------
    # DIAGNOSTIC SHAP
    # -----------------------------------------

    st.subheader("4. Diagnostic individuel — SHAP")

    st.write(
        "Le diagnostic analyse les contributions des paramètres "
        "pour le disque qui vient d'être saisi."
    )

    st.caption(
        "Une contribution SHAP positive augmente la prédiction "
        "du défaut étudié. Une contribution négative la diminue. "
        "SHAP explique le modèle, pas une causalité physique."
    )

    noms_cibles = {
        "DTV_Final_um": "DTV final",
        "Lateral_Runout_Final_um": "Faux-rond final"
    }

    variables_a_verifier = set()

    diag_col1, diag_col2 = st.columns(2)

    for colonne, cible in zip(
        [diag_col1, diag_col2],
        ["DTV_Final_um", "Lateral_Runout_Final_um"]
    ):

        with colonne:

            st.markdown(f"### {noms_cibles[cible]}")

            contributions = diagnostic.get(cible)

            if contributions is None:

                st.warning(
                    "Le diagnostic SHAP n'a pas pu être calculé."
                )

                if cible in erreurs_shap:
                    st.caption(erreurs_shap[cible])

                continue

            risques = contributions[
                contributions > 0
            ].sort_values(ascending=False).head(5)

            if risques.empty:

                risques = contributions.abs().sort_values(
                    ascending=False
                ).head(5)

                st.info(
                    "Aucune contribution positive détectée parmi "
                    "les variables analysées. Voici les variables "
                    "les plus influentes en valeur absolue."
                )

            tableau = []

            for feature, contribution in risques.items():

                valeur = X_disque.iloc[0][feature]

                tableau.append({
                    "Paramètre": feature,
                    "Valeur saisie": str(valeur),
                    "Contribution SHAP": round(float(contribution), 4)
                })

                if contribution > 0:
                    variables_a_verifier.add(feature)

            st.dataframe(
                pd.DataFrame(tableau),
                use_container_width=True,
                hide_index=True
            )

    st.markdown("---")

    # -----------------------------------------
    # MAINTENANCE PREVENTIVE
    # -----------------------------------------

    st.subheader("5. Maintenance préventive et actions correctives")

    if variables_a_verifier:

        st.write(
            "Les paramètres suivants contribuent positivement "
            "aux prédictions de défaut. Ils doivent être vérifiés "
            "en priorité."
        )

        for feature in sorted(variables_a_verifier):

            actions = recommandations_feature(feature)

            with st.expander(
                f"🔧 {feature}",
                expanded=True
            ):

                st.markdown("**Vérification recommandée**")

                st.write(actions["verification"])

                st.markdown("**Action corrective / maintenance**")

                st.write(actions["action"])

    else:

        st.info(
            "Aucun contributeur SHAP positif n'a été identifié "
            "ou le diagnostic individuel est indisponible. "
            "Vérifier les paramètres selon les plages opératoires "
            "validées."
        )

    st.markdown("---")

    st.caption(
        "Les recommandations sont des pistes de vérification. "
        "Elles doivent être validées par le responsable qualité "
        "ou maintenance avant intervention."
    )


# =========================================================
# 11. NAVIGATION
# =========================================================

st.sidebar.title("🛡️ BRAKEGUARD AI")
st.sidebar.caption("Intelligent Quality Prediction")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Nouvelle analyse",
        "Résultats & Décision",
        "Historique"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("QUALITY & MAINTENANCE")

if erreur_metadata:
    st.sidebar.error("Erreur métadonnées.")

if erreur_modeles:
    st.sidebar.error("Erreur modèles.")


# =========================================================
# PAGE 1 : DASHBOARD
# =========================================================

if page == "Dashboard":

    st.title("BRAKEGUARD AI")

    st.subheader("Intelligent Quality Prediction System")

    st.caption(
        "Quality Control • Predictive Analytics • Maintenance Support"
    )

    st.markdown("---")

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.metric("Modèles prédictifs", "2")

    with k2:
        st.metric("Cibles qualité", "2")

    with k3:
        st.metric(
            "Variables d'entrée",
            len(FEATURE_COLUMNS) if metadata_disponible else "29"
        )

    with k4:
        st.metric("Contrôle", "Avant finition")

    st.markdown("---")

    st.subheader("Fonctionnement de BrakeGuard AI")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.info("**1. Saisie**")
        st.write("Entrée des 29 paramètres du disque.")

    with c2:
        st.info("**2. Prédiction**")
        st.write("DTV final et faux-rond final.")

    with c3:
        st.success("**3. Diagnostic**")
        st.write("Probabilités et analyse SHAP individuelle.")

    with c4:
        st.warning("**4. Décision**")
        st.write("Alerte qualité et recommandations.")

    st.markdown("---")

    st.subheader("Les deux modèles prédictifs")

    a, b = st.columns(2)

    with a:

        with st.container(border=True):

            st.markdown("### Modèle DTV")

            st.write("**Algorithme :** Régression linéaire")

            st.write("**MAE test :** 0,6881 µm")

            st.write("**R² test :** 0,7766")

    with b:

        with st.container(border=True):

            st.markdown("### Modèle faux-rond")

            st.write("**Algorithme :** XGBoost optimisé")

            st.write("**MAE test :** 1,6746 µm")

            st.write("**R² test :** 0,8614")

    st.markdown("---")

    st.subheader("Les fonctions de BrakeGuard AI")

    fonction1, fonction2 = st.columns(2)

    with fonction1:

        st.markdown("### Prédiction et conformité")

        st.write("- Prédiction du DTV final.")

        st.write("- Prédiction du faux-rond final.")

        st.write("- Probabilité de conformité individuelle.")

        st.write("- Probabilité de conformité globale.")

    with fonction2:

        st.markdown("### Diagnostic et maintenance")

        st.write("- Identification des variables influentes avec SHAP.")

        st.write("- Détection des contributions qui augmentent le risque.")

        st.write("- Alerte qualité.")

        st.write("- Actions correctives et maintenance préventive.")

    st.markdown("---")

    st.info(
        "Pour analyser un disque, ouvre l'onglet Nouvelle analyse, "
        "renseigne les paramètres et clique sur LANCER L'ANALYSE."
    )


# =========================================================
# PAGE 2 : NOUVELLE ANALYSE
# =========================================================

elif page == "Nouvelle analyse":

    st.title("Nouvelle analyse")

    st.caption(
        "Analyse d'un disque après usinage grossier "
        "et avant finition."
    )

    st.markdown("---")

    if not metadata_disponible:

        st.error(
            "Le fichier brakeguard_metadata.joblib est absent "
            "ou incorrect."
        )

        if erreur_metadata:
            st.code(erreur_metadata)

    else:

        st.subheader("Paramètres du disque")

        st.caption(
            f"{len(FEATURE_COLUMNS)} variables utilisées par les modèles."
        )

        categories = [
            "Matière première",
            "Paramètres d'usinage grossier",
            "Mesures intermédiaires",
            "Refroidissement et bridage",
            "Données de meule",
            "Consignes prévues de finition",
            "Autres paramètres"
        ]

        valeurs = {}

        with st.form("formulaire_nouvelle_analyse"):

            for categorie in categories:

                features_categorie = [
                    f for f in FEATURE_COLUMNS
                    if categorie_feature(f) == categorie
                ]

                if not features_categorie:
                    continue

                with st.expander(categorie, expanded=True):

                    colonnes = st.columns(2)

                    for i, feature in enumerate(features_categorie):

                        with colonnes[i % 2]:

                            if feature in NUMERIC_FEATURES:

                                default = ARTIFACTS.get(
                                    "numeric_defaults", {}
                                ).get(feature, 0.0)

                                valeurs[feature] = st.number_input(
                                    feature,
                                    value=float(default),
                                    format="%.4f",
                                    key=f"input_{feature}"
                                )

                            else:

                                options = ARTIFACTS.get(
                                    "categorical_options", {}
                                ).get(feature, [])

                                options = list(options)

                                if not options:
                                    options = [
                                        "Non_applicable_ou_absent"
                                    ]

                                valeurs[feature] = st.selectbox(
                                    feature,
                                    options=options,
                                    key=f"select_{feature}"
                                )

            st.markdown("---")

            lancer = st.form_submit_button(
                "LANCER L'ANALYSE BRAKEGUARD AI",
                use_container_width=True
            )

        if lancer:

            X_disque = pd.DataFrame(
                [[valeurs[f] for f in FEATURE_COLUMNS]],
                columns=FEATURE_COLUMNS
            )

            st.session_state["X_disque"] = X_disque

            st.session_state["analyse_lancee"] = True

            st.session_state["resultats_actuels"] = None

            st.session_state["diagnostic_actuel"] = None

            # Lancer prediction et probabilites
            if (
                MODELS is not None
                and ERRORS_OOF is not None
                and TOLERANCES is not None
            ):

                try:

                    with st.spinner(
                        "BrakeGuard AI analyse le disque..."
                    ):

                        resultats = calculer_resultats(X_disque)

                        diagnostic, erreurs_shap = (
                            calculer_diagnostic_individuel(X_disque)
                        )

                    st.session_state["resultats_actuels"] = resultats

                    st.session_state["diagnostic_actuel"] = diagnostic

                    st.session_state["erreurs_shap"] = erreurs_shap

                    # Enregistrer l'analyse dans l'historique
                    st.session_state["historique"].append({

                        "Date": datetime.now().strftime(
                            "%d/%m/%Y %H:%M"
                        ),

                        "DTV prédit (µm)": round(
                            resultats["prediction_dtv"], 2
                        ),

                        "Faux-rond prédit (µm)": round(
                            resultats["prediction_runout"], 2
                        ),

                        "Conformité DTV (%)": round(
                            resultats["p_dtv"], 2
                        ),

                        "Conformité faux-rond (%)": round(
                            resultats["p_runout"], 2
                        ),

                        "Conformité globale (%)": round(
                            resultats["p_global"], 2
                        ),

                        "Décision": resultats["decision"]

                    })

                except Exception as erreur:

                    st.error(
                        "Erreur pendant l'analyse du disque."
                    )

                    st.exception(erreur)

            else:

                st.error(
                    "Les modèles ne sont pas chargés. "
                    "Vérifie brakeguard_artifacts.joblib."
                )

                if erreur_modeles:
                    st.code(erreur_modeles)

        # Afficher les resultats immediatement apres le formulaire
        if st.session_state["resultats_actuels"] is not None:

            afficher_resultats(
                st.session_state["resultats_actuels"],
                st.session_state["diagnostic_actuel"],
                st.session_state.get("erreurs_shap", {}),
                st.session_state["X_disque"]
            )


# =========================================================
# PAGE 3 : RESULTATS ET DECISION
# =========================================================

elif page == "Résultats & Décision":

    st.title("Résultats & Décision")

    if st.session_state["resultats_actuels"] is None:

        st.warning(
            "Aucun résultat disponible. "
            "Lance d'abord une analyse dans Nouvelle analyse."
        )

    else:

        afficher_resultats(
            st.session_state["resultats_actuels"],
            st.session_state["diagnostic_actuel"],
            st.session_state.get("erreurs_shap", {}),
            st.session_state["X_disque"]
        )


# =========================================================
# PAGE 4 : HISTORIQUE
# =========================================================

elif page == "Historique":

    st.title("Historique des analyses")

    st.caption(
        "Historique des prédictions, probabilités et décisions."
    )

    st.markdown("---")

    if st.session_state["historique"]:

        df_historique = pd.DataFrame(
            st.session_state["historique"]
        )

        st.dataframe(
            df_historique,
            use_container_width=True,
            hide_index=True
        )

        csv = df_historique.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "Télécharger l'historique CSV",
            data=csv,
            file_name="historique_brakeguard.csv",
            mime="text/csv"
        )

    else:

        st.info("Aucune analyse enregistrée.")
