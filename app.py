"""Application Streamlit de correction du TP Bank Marketing.

Installation : pip install streamlit pandas numpy scikit-learn plotly
Lancement : streamlit run app.py
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Bank Marketing - Machine Learning", page_icon="🏦", layout="wide")

TITLE = "Bank Marketing - Machine Learning"
PREDICTORS = ["age", "job", "marital", "education", "balance", "housing", "loan"]
NUMERIC_FEATURES = ["age", "balance"]
CATEGORICAL_FEATURES = ["job", "marital", "education", "housing", "loan"]
TARGET = "y"
DEFAULT_PARAMS = {
    "Régression logistique": {"C": 1.0},
    "Arbre de décision": {"max_depth": 5},
    "Forêt aléatoire": {"n_estimators": 100},
}


@st.cache_data(show_spinner=False)
def parse_csv(payload: bytes) -> pd.DataFrame:
    """Lire un CSV Bank Marketing séparé par des points-virgules."""
    return pd.read_csv(io.BytesIO(payload), sep=";")


def local_csv_path() -> Path | None:
    """Trouver le jeu fourni ou l'emplacement décrit dans l'énoncé."""
    folder = Path(__file__).resolve().parent
    candidates = [
        folder / "bank-full_094603.csv",
        folder / "bank-full.csv",
        folder / "data" / "bank-full.csv",
    ]
    return next((path for path in candidates if path.is_file()), None)


def validate_dataset(data: pd.DataFrame) -> None:
    required = set(PREDICTORS + [TARGET])
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(
            "Colonnes requises absentes : " + ", ".join(missing)
            + ". Vérifiez que le CSV utilise le séparateur point-virgule (;)."
        )
    invalid_targets = sorted(set(data[TARGET].dropna().unique()).difference({"yes", "no"}))
    if data[TARGET].isna().any() or invalid_targets:
        raise ValueError("La colonne y doit contenir uniquement les valeurs yes et no, sans valeur manquante.")


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_estimator(model_name: str, params: dict):
    if model_name == "Régression logistique":
        return LogisticRegression(C=float(params["C"]), max_iter=1000, random_state=42)
    if model_name == "Arbre de décision":
        return DecisionTreeClassifier(max_depth=int(params["max_depth"]), random_state=42)
    if model_name == "Forêt aléatoire":
        return RandomForestClassifier(
            n_estimators=int(params["n_estimators"]), random_state=42, n_jobs=-1
        )
    raise ValueError(f"Modèle inconnu : {model_name}")


def train_and_evaluate(data: pd.DataFrame, model_name: str, params: dict) -> dict:
    X = data[PREDICTORS].copy()
    y = data[TARGET].map({"no": 0, "yes": 1}).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessing", build_preprocessor()),
            ("classifier", build_estimator(model_name, params)),
        ]
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = {
        "Accuracy": float(accuracy_score(y_test, predictions)),
        "Precision": float(precision_score(y_test, predictions, zero_division=0)),
        "Recall": float(recall_score(y_test, predictions, zero_division=0)),
        "F1-score": float(f1_score(y_test, predictions, zero_division=0)),
    }
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()
    return {"pipeline": pipeline, "metrics": metrics, "confusion": matrix, "params": dict(params)}


def metrics_frame(models: dict) -> pd.DataFrame:
    rows = [{"Modèle": name, **result["metrics"]} for name, result in models.items()]
    if not rows:
        return pd.DataFrame(columns=["Modèle", "Accuracy", "Precision", "Recall", "F1-score"])
    return pd.DataFrame(rows).sort_values("F1-score", ascending=False).reset_index(drop=True)


def show_confusion(name: str, result: dict) -> None:
    matrix = np.asarray(result["confusion"])
    fig = px.imshow(
        matrix,
        text_auto=True,
        color_continuous_scale="Blues",
        x=["Prédit no", "Prédit yes"],
        y=["Réel no", "Réel yes"],
        title=f"Matrice de confusion — {name}",
    )
    fig.update_layout(xaxis_title="Classe prédite", yaxis_title="Classe réelle")
    st.plotly_chart(fig, use_container_width=True)


def page_title(text: str) -> None:
    """Afficher un titre de page turquoise, en conservant un vrai niveau H1."""
    st.markdown(f"# :primary[{text}]")


def section_title(text: str) -> None:
    """Afficher un titre de section bleu, en conservant un vrai niveau H2."""
    st.markdown(f"## :blue[{text}]")


st.sidebar.markdown("# :primary[Menu principal]")
pages = ["Accueil", "Données", "Visualisation", "Apprentissage", "Évaluation", "Prédiction"]
page = st.sidebar.radio("Aller à", pages)
uploaded_file = st.sidebar.file_uploader("Charger un CSV (facultatif)", type=["csv"])
st.sidebar.caption("Le séparateur attendu est le point-virgule (;).")

if uploaded_file is not None:
    csv_bytes = uploaded_file.getvalue()
    source_name = uploaded_file.name
else:
    source_path = local_csv_path()
    if source_path is None:
        st.error(
            "CSV introuvable. Placez bank-full_094603.csv à côté de app.py, "
            "ou chargez votre fichier avec le bouton latéral."
        )
        st.stop()
    csv_bytes = source_path.read_bytes()
    source_name = source_path.name

try:
    df = parse_csv(csv_bytes)
    validate_dataset(df)
except Exception as error:
    st.error(f"Impossible de lire le jeu de données : {error}")
    st.stop()

source_signature = hashlib.sha256(csv_bytes).hexdigest()
if st.session_state.get("source_signature") != source_signature:
    st.session_state["source_signature"] = source_signature
    st.session_state["trained_models"] = {}

st.session_state.setdefault("trained_models", {})
trained_models = st.session_state["trained_models"]

if page == "Accueil":
    page_title(TITLE)
    section_title("Machine Learning Dashboard")
    st.write(
        "Analysez les campagnes Bank Marketing, comparez des modèles de classification "
        "et estimez la souscription d'un nouveau client."
    )
    st.caption(f"Jeu chargé : {source_name}")
    subscribed = int(df[TARGET].eq("yes").sum())
    col1, col2, col3 = st.columns(3)
    col1.metric("Clients", f"{len(df):,}".replace(",", " "))
    col2.metric("Variables retenues", len(PREDICTORS) + 1)
    col3.metric("Souscriptions", f"{100 * subscribed / len(df):.2f} %")
    st.info("Utilisez le menu latéral pour explorer les données, entraîner et évaluer les modèles, puis tester une prédiction.")

elif page == "Données":
    page_title("Données")
    st.write(f"Fichier : **{source_name}** — séparateur `;`.")
    col1, col2 = st.columns(2)
    col1.metric("Lignes", f"{len(df):,}".replace(",", " "))
    col2.metric("Colonnes", len(df.columns))
    section_title("Dix premières observations")
    st.dataframe(df.head(10), use_container_width=True)
    section_title("Statistiques descriptives")
    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)
    section_title("Valeurs manquantes")
    missing = df.isna().sum().rename("Valeurs manquantes").to_frame()
    st.dataframe(missing, use_container_width=True)
    section_title("Filtrer les clients selon l'âge")
    age_min, age_max = int(df["age"].min()), int(df["age"].max())
    age_range = st.slider("Âge", min_value=age_min, max_value=age_max, value=(age_min, age_max))
    filtered = df[df["age"].between(age_range[0], age_range[1])]
    st.write(f"{len(filtered):,} clients correspondent au filtre.".replace(",", " "))
    st.dataframe(filtered, use_container_width=True, height=350)
    positive_rate = 100 * df[TARGET].eq("yes").mean()
    st.markdown(
        f"**Réponses :** {len(df):,} clients; `age`, `balance`, `day`, `duration`, "
        f"`campaign`, `pdays` et `previous` sont numériques; les autres colonnes sont "
        f"catégorielles. Taux de souscription : **{positive_rate:.2f} %**."
    )

elif page == "Visualisation":
    page_title("Visualisation")
    left, right = st.columns(2)
    with left:
        counts = df[TARGET].value_counts().rename_axis("Souscription").reset_index(name="Clients")
        st.plotly_chart(
            px.pie(counts, names="Souscription", values="Clients", hole=0.35,
                   title="Distribution des souscriptions"),
            use_container_width=True,
        )
        st.plotly_chart(
            px.histogram(df, x="age", nbins=30, marginal="box",
                         title="Distribution de l'âge des clients",
                         labels={"age": "Âge", "count": "Nombre de clients"}),
            use_container_width=True,
        )
    with right:
        job_rates = (
            df.assign(souscrit=df[TARGET].eq("yes").astype(int))
              .groupby("job", as_index=False)["souscrit"].mean()
        )
        job_rates["taux_souscription_pct"] = 100 * job_rates["souscrit"]
        job_rates = job_rates.sort_values("taux_souscription_pct", ascending=False)
        st.plotly_chart(
            px.bar(job_rates, x="job", y="taux_souscription_pct",
                   title="Taux de souscription par profession",
                   labels={"job": "Profession", "taux_souscription_pct": "Souscriptions (%)"}),
            use_container_width=True,
        )
        st.plotly_chart(
            px.box(df, x=TARGET, y="balance", points="outliers",
                   title="Solde bancaire selon la souscription",
                   labels={TARGET: "Souscription", "balance": "Solde bancaire moyen"}),
            use_container_width=True,
        )
    st.markdown(
        "**Lecture :** `no` est la classe majoritaire. Dans ce jeu, étudiants, retraités et "
        "personnes sans emploi figurent parmi les professions aux taux les plus élevés. "
        "Le solde médian des souscripteurs est supérieur, avec un chevauchement des distributions."
    )

elif page == "Apprentissage":
    page_title("Apprentissage")
    model_name = st.selectbox("Algorithme", list(DEFAULT_PARAMS))
    params = dict(DEFAULT_PARAMS[model_name])
    if model_name == "Régression logistique":
        params["C"] = st.slider("C", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
    elif model_name == "Arbre de décision":
        params["max_depth"] = st.slider("Profondeur maximale", min_value=1, max_value=30, value=5)
    else:
        params["n_estimators"] = st.slider("Nombre d'arbres", min_value=10, max_value=300, value=100, step=10)
    st.caption("Partition commune : test_size=0.2, random_state=42, stratify=y.")
    st.caption("Prétraitement dans le pipeline : StandardScaler et OneHotEncoder(handle_unknown='ignore').")
    if st.button("Valider la configuration et entraîner", type="primary"):
        with st.spinner("Entraînement du modèle en cours…"):
            try:
                result = train_and_evaluate(df, model_name, params)
                trained_models[model_name] = result
                st.session_state["trained_models"] = trained_models
                st.success(f"{model_name} entraîné.")
                st.dataframe(pd.DataFrame([result["metrics"]]).style.format("{:.3f}"), use_container_width=True)
            except Exception as error:
                st.error(f"L'entraînement a échoué : {error}")
    if trained_models:
        section_title("Modèles entraînés dans cette session")
        st.dataframe(metrics_frame(trained_models).style.format(
            {"Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}
        ), use_container_width=True)

elif page == "Évaluation":
    page_title("Évaluation des modèles")
    st.write("Les trois modèles sont comparés sur la même partition stratifiée de test.")
    if st.button("Entraîner et comparer les trois modèles", type="primary"):
        comparison_models = {}
        with st.spinner("Entraînement des trois modèles de référence…"):
            try:
                for name, params in DEFAULT_PARAMS.items():
                    comparison_models[name] = train_and_evaluate(df, name, params)
                st.session_state["trained_models"] = comparison_models
                trained_models = comparison_models
                st.success("Les trois modèles ont été entraînés sur la même partition.")
            except Exception as error:
                st.error(f"La comparaison a échoué : {error}")
    if not trained_models:
        st.warning("Aucun modèle entraîné. Lancez d'abord l'apprentissage ou comparez les trois modèles ci-dessus.")
    else:
        table = metrics_frame(trained_models)
        section_title("Métriques")
        st.dataframe(table.style.format(
            {"Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}
        ), use_container_width=True)
        if len(table) > 1:
            long_table = table.melt(id_vars="Modèle", var_name="Métrique", value_name="Score")
            st.plotly_chart(
                px.bar(long_table, x="Modèle", y="Score", color="Métrique", barmode="group",
                       title="Comparaison des modèles", range_y=[0, 1]),
                use_container_width=True,
            )
        selected_eval_model = st.selectbox("Matrice de confusion", list(trained_models))
        show_confusion(selected_eval_model, trained_models[selected_eval_model])
        if len(trained_models) == len(DEFAULT_PARAMS):
            best = table.iloc[0]
            st.info(
                f"Meilleur F1-score : **{best['Modèle']}** ({best['F1-score']:.3f}). "
                "L'Accuracy seule ne suffit pas, car environ 88 % des clients de ce jeu sont `no`."
            )

elif page == "Prédiction":
    page_title("Prédiction d'un nouveau client")
    if not trained_models:
        st.warning("Aucun modèle entraîné dans cette session. Ouvrez Apprentissage ou Évaluation d'abord.")
        st.stop()
    default_model = max(
        trained_models,
        key=lambda name: trained_models[name]["metrics"]["F1-score"],
    )
    model_name = st.selectbox("Modèle à utiliser", list(trained_models),
                              index=list(trained_models).index(default_model))
    category_options = {
        feature: sorted(df[feature].dropna().astype(str).unique().tolist())
        for feature in CATEGORICAL_FEATURES
    }
    age_low, age_high = int(df["age"].min()), int(df["age"].max())
    balance_low, balance_high = int(df["balance"].min()), int(df["balance"].max())
    with st.form("client_prediction_form"):
        age = st.number_input("Âge", min_value=age_low, max_value=age_high,
                              value=min(max(35, age_low), age_high), step=1)
        job = st.selectbox("Profession", category_options["job"])
        marital = st.selectbox("Situation matrimoniale", category_options["marital"])
        education = st.selectbox("Niveau d'études", category_options["education"])
        balance = st.number_input("Solde bancaire", min_value=balance_low, max_value=balance_high,
                                  value=min(max(2500, balance_low), balance_high), step=100)
        housing = st.selectbox("Crédit immobilier", category_options["housing"])
        loan = st.selectbox("Prêt personnel", category_options["loan"])
        submitted = st.form_submit_button("Prédire la souscription", type="primary")
    if submitted:
        client = pd.DataFrame([{
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "balance": balance,
            "housing": housing,
            "loan": loan,
        }], columns=PREDICTORS)
        pipeline = trained_models[model_name]["pipeline"]
        predicted_class = int(pipeline.predict(client)[0])
        positive_index = list(pipeline.classes_).index(1)
        probability = float(pipeline.predict_proba(client)[0, positive_index])
        label = "yes — souscription probable" if predicted_class == 1 else "no — souscription non prédite"
        section_title(f"Classe prédite : {label}")
        st.metric("Probabilité estimée de souscription", f"{probability:.1%}")
        st.caption("Cette probabilité est une estimation statistique et ne garantit pas le comportement du client.")
