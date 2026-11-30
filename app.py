import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Welche Kasse ist schneller?", page_icon="🛒", layout="wide")
st.markdown('''<style>
.stApp {background:#f5f7fa;color:#142337} [data-testid="stMetric"] {background:white;padding:20px;border-radius:12px;border:1px solid #e3e8ee}
h1,h2,h3 {color:#142c43} .intro {color:#596b7a;font-size:1.1rem} .tag {color:#007b78;font-weight:700;letter-spacing:.1em;font-size:.8rem}
</style>''', unsafe_allow_html=True)

FEATURES = ["Kunden", "Artikel gesamt", "Barzahlungen", "Störungen", "Erfahrung", "Stoßzeit"]

@st.cache_data
def create_data():
    rng = np.random.default_rng(42)
    n = 3500
    customers = rng.integers(1, 9, n)
    items = np.array([rng.integers(int(c)*3, int(c)*20+1) for c in customers])
    cash = np.array([rng.binomial(int(c), .32) for c in customers])
    disruptions = rng.binomial(customers, .12)
    experience = rng.integers(1, 6, n)
    peak = rng.binomial(1, .42, n)
    # Simulation of checkout processes; seconds, with interactions and noise.
    duration = (items * (3.6 - .35 * experience + .35 * peak)
                + customers * 17 + cash * 9 + disruptions * (32 + 3 * peak)
                + rng.normal(0, 12 + 2 * customers, n))
    data = pd.DataFrame({"Kunden": customers, "Artikel gesamt": items,
                         "Barzahlungen": cash, "Störungen": disruptions,
                         "Erfahrung": experience, "Stoßzeit": peak})
    data["Wartezeit (Sek.)"] = np.maximum(duration, 10)
    return data

@st.cache_resource
def train_model():
    data = create_data()
    X_train, X_test, y_train, y_test = train_test_split(data[FEATURES], data["Wartezeit (Sek.)"], test_size=.25, random_state=21)
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=21, n_jobs=1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    # Fit a simple reference rule using training data only.
    slope, intercept = np.polyfit(X_train["Kunden"], y_train, 1)
    baseline = intercept + slope * X_test["Kunden"]
    imp = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=21, scoring="neg_mean_absolute_error", n_jobs=1)
    return model, mean_absolute_error(y_test, pred), mean_absolute_error(y_test, baseline), pd.Series(imp.importances_mean, index=FEATURES).sort_values()

def fmt(seconds):
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d} min"

model, ml_error, rule_error, importance = train_model()

st.markdown('<div class="tag">PROCESS EXCELLENCE · MACHINE LEARNING ERLEBEN</div>', unsafe_allow_html=True)
st.title("Welche Kasse ist schneller?")
st.markdown('<p class="intro">Vom Bauchgefühl zur datenbasierten Entscheidung – eine interaktive Reise durch Machine Learning am Beispiel der Supermarktkasse.</p>', unsafe_allow_html=True)
st.caption("Workshop-Demonstration · Alle Daten und Ergebnisse sind simuliert und dienen der Veranschaulichung.")

with st.sidebar:
    st.header("Ihr Szenario")
    st.write("Passen Sie die vier Warteschlangen an. Die Zahlen beschreiben jeweils die gesamte Schlange vor Ihnen.")
    if st.button("Beispiel zurücksetzen", use_container_width=True):
        for key in list(st.session_state):
            if key.startswith(("lane_", "choice", "reveal")):
                del st.session_state[key]
        st.rerun()
    defaults = {"A": (5, 45, 2, 0, 3, True), "B": (4, 32, 1, 0, 4, True), "C": (3, 48, 2, 1, 2, True), "D": (6, 24, 0, 0, 5, True)}
    rows = []
    for lane, values in defaults.items():
        with st.expander(f"Kasse {lane}", expanded=False):
            customers = st.slider("Kunden vor Ihnen", 1, 8, values[0], key=f"lane_{lane}_customers")
            items = st.slider("Artikel insgesamt", 3, 160, values[1], key=f"lane_{lane}_items")
            cash = st.slider("Davon Barzahlungen", 0, customers, min(values[2], customers), key=f"lane_{lane}_cash")
            disruptions = st.slider("Störungen / Rückfragen", 0, customers, min(values[3], customers), key=f"lane_{lane}_disruptions")
            experience = st.slider("Erfahrung der Kassenkraft", 1, 5, values[4], key=f"lane_{lane}_experience", help="1 = gering, 5 = hoch")
            peak = st.checkbox("Stoßzeit", values[5], key=f"lane_{lane}_peak")
            rows.append([customers, items, cash, disruptions, experience, int(peak)])

scenario = pd.DataFrame(rows, columns=FEATURES, index=list(defaults))
scenario.index.name = "Kasse"
predictions = pd.Series(model.predict(scenario), index=scenario.index)

st.divider()
st.subheader("1 · Erst das Bauchgefühl")
st.write("Sie sehen zunächst nur, wie viele Menschen anstehen. Für welche Kasse entscheiden Sie sich?")
cols = st.columns(4)
for col, (lane, row) in zip(cols, scenario.iterrows()):
    col.metric(f"Kasse {lane}", f"{int(row['Kunden'])} Personen")
choice = st.radio("Meine Wahl", list(scenario.index), horizontal=True, key="choice", index=None)
if st.button("Prognose aufdecken", type="primary", disabled=choice is None):
    st.session_state.reveal = True

if st.session_state.get("reveal") and choice is not None:
    st.divider()
    st.subheader("2 · Was steckt hinter der Wartezeit?")
    st.write("Die Anzahl der Personen ist nur ein Teil des Bildes. Artikel, Zahlart, Störungen und die Erfahrung beeinflussen die Prozesszeit ebenfalls.")
    display = scenario.copy()
    display["Stoßzeit"] = display["Stoßzeit"].map({1: "Ja", 0: "Nein"})
    st.dataframe(display, use_container_width=True)
    st.caption("Erfahrung: 1 = gering, 5 = hoch. Die Simulation fasst mehrere Prozessschritte zu einer Wartezeit zusammen.")

    st.subheader("3 · Das Modell macht eine Prognose")
    fastest = predictions.idxmin()
    shortest = scenario["Kunden"].idxmin()
    c1, c2, c3 = st.columns(3)
    c1.metric("Ihre Wahl", f"Kasse {choice}", fmt(predictions[choice]))
    c2.metric("Wenigste Personen", f"Kasse {shortest}", fmt(predictions[shortest]))
    c3.metric("Modell-Empfehlung", f"Kasse {fastest}", fmt(predictions[fastest]))
    if choice == fastest:
        st.success("Ihre Wahl liegt auch nach der Modellprognose vorne.")
    else:
        st.info(f"Das Modell schätzt Kasse {fastest} gegenüber Ihrer Wahl um {fmt(predictions[choice] - predictions[fastest])} schneller ein.")
    st.bar_chart(predictions.rename("Prognose in Sekunden"), horizontal=True, color="#008b87")
    st.caption("Prognosen sind Schätzungen, keine garantierten Wartezeiten. Bei Gleichstand der Personenzahl wird die erste Kasse gewählt.")

    st.divider()
    st.subheader("4 · Wie lernt und prüft das Modell?")
    a, b, c = st.columns(3)
    a.markdown("**1. Beispiele sammeln**  \nSimulierte Schlangen mit bekannten Wartezeiten bilden die Datenbasis.")
    b.markdown("**2. Muster lernen**  \nEin Random Forest lernt Zusammenhänge aus einem Teil der Beispiele.")
    c.markdown("**3. Unbekannte Fälle prüfen**  \nEin zurückgehaltener Testdatensatz prüft das Modell und eine einfache Vergleichsregel.")
    m1, m2 = st.columns(2)
    m1.metric("Mittlerer Fehler · Modell", f"{ml_error:.0f} Sek.")
    m2.metric("Mittlerer Fehler · Personen-Regel", f"{rule_error:.0f} Sek.")
    st.caption("Mittlerer absoluter Fehler auf denselben simulierten Testfällen. Die Vergleichsregel schätzt die Zeit nur anhand der Personenzahl; beide Verfahren wurden ausschließlich mit Trainingsdaten angepasst.")
    with st.expander("Welche Merkmale sind für das Modell hilfreich?"):
        st.write("Für jedes Merkmal werden im Testdatensatz die Werte vertauscht. Je stärker dadurch der mittlere Fehler steigt, desto wichtiger war das Merkmal für dieses Modell.")
        st.bar_chart(importance.rename("Zusätzlicher Fehler in Sekunden"), horizontal=True, color="#008b87")
        st.caption("Permutation Importance auf simulierten Testdaten; keine Kausalwirkung und keine Aussage über einen realen Supermarkt.")
    with st.expander("Grenzen der Demo"):
        st.write("Die Daten wurden nach einer vereinfachten Formel erzeugt. In der Realität wären nicht alle Merkmale vorab sichtbar; insbesondere künftige Störungen und Zahlarten sind unsicher. Die Demo unterstellt diese Angaben als bekannt. Für einen Praxiseinsatz braucht es verfügbare, hochwertige Daten, eine Prüfung auf echten Fällen und laufende Überwachung.")
    st.divider()
    st.subheader("5 · Wo ist Ihre Supermarktkasse?")
    st.write("Übertragen Sie das Prinzip auf einen wiederkehrenden Prozess in Ihrem Unternehmen:")
    st.markdown("- **Auftragsabwicklung:** Wann ist ein Auftrag fertig? Einflussgrößen sind etwa Positionen, Varianten und Rückfragen.\n- **Fertigung:** Wie lange dauert ein Auftrag? Losgröße, Material und Maschine können eine Rolle spielen.\n- **Logistik und Service:** Wie viel Personal oder Zeit wird benötigt? Historische Aufträge, Tageszeit und Erfahrung liefern mögliche Hinweise.")
    st.info("Workshop-Frage: Welche Entscheidung treffen Sie regelmäßig nach Erfahrung – und welche Daten könnten sie verbessern?")
else:
    st.info("Wählen Sie eine Kasse und decken Sie anschließend die Prognose auf.")

