import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Welche Kasse ist schneller?", page_icon="🛒", layout="centered")
st.markdown('''<style>
.stApp {background:#fff; color:#000055; font-family:Calibri,Arial,sans-serif}
html, body, [data-testid="stAppViewContainer"], [data-testid="stAppViewContainer"] > section {max-width:100%; overflow-x:hidden}
[data-testid="stMain"] {flex:1 1 0%; width:0; min-width:0; max-width:100%; overflow-x:hidden}
[data-testid="stMainBlockContainer"] {width:auto; max-width:100%; min-width:0; padding:2rem clamp(1rem, 3vw, 3rem) 4rem; box-sizing:border-box}
[data-testid="stMain"] [data-testid="stVerticalBlock"], [data-testid="stMain"] [data-testid="stHorizontalBlock"] {min-width:0}
[data-testid="stMain"] [data-testid="column"] {min-width:0}
[data-testid="stMain"] p, [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3 {overflow-wrap:anywhere}
@media (max-width: 900px) {
  [data-testid="stMain"] [data-testid="stHorizontalBlock"] {flex-wrap:wrap}
  [data-testid="stMain"] [data-testid="column"] {flex:1 1 200px; width:auto; min-width:0}
  h1 {font-size:clamp(2rem, 5vw, 3rem)}
}
h1,h2,h3 {color:#000055; font-family:Calibri,Arial,sans-serif; font-weight:700}
h1 {letter-spacing:-.025em}
.intro {color:#4b5672;font-size:1.12rem;max-width:100%;white-space:normal;overflow-wrap:anywhere}
.tag {color:#6688bb;font-weight:700;letter-spacing:.13em;font-size:.78rem}
[data-testid="stSidebar"] {background:#f1f3f9; border-right:1px solid #d5daea}
[data-testid="stMetric"] {background:#f3f5fa;padding:16px;min-width:0;overflow:hidden;border-radius:0;border-left:4px solid #000055}
[data-testid="stMetricLabel"] {color:#43516e}
[data-testid="stMetricValue"] {font-size:clamp(1.25rem, 2.5vw, 2rem)}
.stButton button[kind="primary"] {background:#000055;border-color:#000055;color:white;border-radius:0}
.stButton button[kind="primary"]:hover {background:#334c84;border-color:#334c84;color:white}
.stButton button {border-radius:0}
[data-testid="stExpander"] {border-color:#d5daea;border-radius:0}
hr {border-color:#d5daea}
.checkout-card {background:#f1f3f9;border-top:4px solid #000055;padding:14px 12px 12px;min-height:180px;box-sizing:border-box}
.checkout-card.selected {background:#e5eaf7;outline:2px solid #6688bb;outline-offset:-2px}
.checkout-label {font-size:1.05rem;font-weight:700;color:#000055}
.checkout-scene {display:flex;align-items:flex-end;gap:4px;min-height:74px;padding:12px 0 5px;border-bottom:3px solid #bbccee;overflow:hidden}
.checkout-register {position:relative;flex:0 0 35px;height:28px;background:#000055;border-radius:3px 3px 0 0;margin-right:3px}
.checkout-register:before {content:"";position:absolute;left:5px;top:-15px;width:19px;height:13px;border:3px solid #000055;background:white}
.checkout-queue {display:flex;flex-wrap:wrap-reverse;align-items:flex-end;gap:5px;min-width:0}
.checkout-person {display:block;width:13px;height:24px;border-radius:7px 7px 3px 3px;background:#6688bb;position:relative;margin-top:12px}
.checkout-person:before {content:"";position:absolute;top:-10px;left:2px;width:9px;height:9px;border-radius:50%;background:#000055}
.checkout-count {font-size:.87rem;color:#43516e;margin-top:8px}
.checkout-result {font-size:.86rem;color:#000055;font-weight:700;margin-top:5px}
</style>''', unsafe_allow_html=True)

FEATURES = ["Kunden", "Artikel gesamt", "Barzahlungsanteil (%)", "Erfahrung", "Stoßzeit", "Wochentag", "Uhrzeit", "Offene Kassen", "Self-Checkout", "Aktionsartikel (%)", "Altersprüfung (%)"]

@st.cache_data
def create_data():
    rng = np.random.default_rng(42)
    n = 3500
    customers = rng.integers(1, 9, n)
    items = np.array([rng.integers(int(c)*3, int(c)*20+1) for c in customers])
    cash = rng.integers(0, 81, n)
    experience = rng.integers(1, 6, n)
    weekday = rng.integers(0, 7, n)
    hour = rng.integers(8, 21, n)
    peak = ((hour >= 16) & (hour <= 19) | (weekday == 5)).astype(int)
    open_lanes = rng.integers(1, 9, n)
    self_checkout = rng.binomial(1, .5, n)
    promotions = rng.integers(0, 61, n)
    age_checks = rng.integers(0, 31, n)
    # Expected shares are known estimates; individual events remain random.
    cash_events = rng.binomial(customers, cash / 100)
    checks = rng.binomial(customers, age_checks / 100)
    disruptions = rng.binomial(customers, .08 + .04 * peak)
    duration = (items * (3.6 - .35 * experience + .35 * peak + .004 * promotions)
                + customers * (17 + 1.5 * peak + 2 / open_lanes)
                + cash_events * 9 + checks * 18 + disruptions * 32
                + rng.normal(0, 12 + 2 * customers, n))
    data = pd.DataFrame({"Kunden": customers, "Artikel gesamt": items,
                         "Barzahlungsanteil (%)": cash, "Erfahrung": experience,
                         "Stoßzeit": peak, "Wochentag": weekday, "Uhrzeit": hour,
                         "Offene Kassen": open_lanes, "Self-Checkout": self_checkout,
                         "Aktionsartikel (%)": promotions, "Altersprüfung (%)": age_checks})
    data["Wartezeit (Sek.)"] = np.maximum(duration, 10)
    return data

@st.cache_resource
def train_model():
    data = create_data()
    X_train, X_test, y_train, y_test = train_test_split(data[FEATURES], data["Wartezeit (Sek.)"], test_size=.25, random_state=21)
    X_train, X_cal, y_train, y_cal = train_test_split(X_train, y_train, test_size=.25, random_state=22)
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=21, n_jobs=1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    # Fit a simple reference rule using training data only.
    slope, intercept = np.polyfit(X_train["Kunden"], y_train, 1)
    baseline = intercept + slope * X_test["Kunden"]
    imp = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=21, scoring="neg_mean_absolute_error", n_jobs=1)
    residuals = np.abs(y_cal - model.predict(X_cal))
    # Split-conformal interval, calibrated without using test cases.
    q = np.quantile(residuals, min(1, np.ceil((len(residuals) + 1) * .9) / len(residuals)), method="higher")
    coverage = np.mean(np.abs(y_test - pred) <= q)
    return model, mean_absolute_error(y_test, pred), mean_absolute_error(y_test, baseline), pd.Series(imp.importances_mean, index=FEATURES).sort_values(), q, coverage

def fmt(seconds):
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d} min"

model, ml_error, rule_error, importance, interval, coverage = train_model()

st.image("assets/wieselhuber-logo.jpeg", width=260)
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
    st.subheader("Rahmenbedingungen")
    weekday = st.selectbox("Wochentag", range(7), format_func=lambda x: ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"][x], index=5, key="lane_weekday")
    hour = st.slider("Uhrzeit", 8, 20, 17, format="%d Uhr", key="lane_hour")
    peak = st.checkbox("Stoßzeit", value=(16 <= hour <= 19 or weekday == 5), key="lane_peak", help="Manuelle Einschätzung für das aktuelle Szenario.")
    open_lanes = st.slider("Geöffnete Kassen", 1, 8, 4, key="lane_open")
    self_checkout = st.checkbox("Self-Checkout verf?gbar", key="lane_self")
    defaults = {"A": (5, 45, 30, 3, 10, 5), "B": (4, 32, 25, 4, 15, 5), "C": (3, 48, 40, 2, 20, 10), "D": (6, 24, 10, 5, 5, 0)}
    rows = []
    for lane, values in defaults.items():
        with st.expander(f"Kasse {lane}", expanded=False):
            customers = st.slider("Kunden vor Ihnen", 1, 8, values[0], key=f"lane_{lane}_customers")
            items = st.slider("Artikel insgesamt", 3, 160, values[1], key=f"lane_{lane}_items")
            cash = st.slider("Erwarteter Barzahlungsanteil (%)", 0, 80, values[2], 5, key=f"lane_{lane}_cash")
            experience = st.slider("Erfahrung der Kassenkraft", 1, 5, values[3], key=f"lane_{lane}_experience", help="1 = gering, 5 = hoch")
            promotions = st.slider("Aktionsartikel (%)", 0, 60, values[4], 5, key=f"lane_{lane}_promotions")
            checks = st.slider("Erwarteter Anteil mit Altersprüfung (%)", 0, 30, values[5], 5, key=f"lane_{lane}_checks")
            rows.append([customers, items, cash, experience, int(peak), weekday, hour, open_lanes, int(self_checkout), promotions, checks])

scenario = pd.DataFrame(rows, columns=FEATURES, index=list(defaults))
scenario.index.name = "Kasse"
predictions = pd.Series(model.predict(scenario), index=scenario.index)

st.divider()
st.subheader("1 · Erst das Bauchgefühl")
st.write("Sie sehen zunächst nur, wie viele Menschen anstehen. Für welche Kasse entscheiden Sie sich?")
cols = st.columns(4)
revealed = st.session_state.get("reveal", False)
for col, (lane, row) in zip(cols, scenario.iterrows()):
    with col:
        count = int(row["Kunden"])
        figures = '<span class="checkout-person"></span>' * count
        selected = " selected" if st.session_state.get("choice") == lane else ""
        result = f'<div class="checkout-result">Prognose: {fmt(predictions[lane])}</div>' if revealed else ""
        if revealed and lane == predictions.idxmin():
            result += '<div class="checkout-result">Modell-Empfehlung</div>'
        st.markdown(f'<div class="checkout-card{selected}"><div class="checkout-label">Kasse {lane}</div><div class="checkout-scene" aria-hidden="true"><div class="checkout-register"></div><div class="checkout-queue">{figures}</div></div><div class="checkout-count">{count} Personen vor Ihnen</div>{result}</div>', unsafe_allow_html=True)
        if st.button(f"Kasse {lane} wählen", key=f"choose_{lane}", use_container_width=True):
            st.session_state.choice = lane
            st.rerun()
choice = st.session_state.get("choice")
if choice:
    st.caption(f"Ihre Wahl: Kasse {choice}")

if st.button("Prognose aufdecken", type="primary", disabled=choice is None):
    st.session_state.reveal = True

if st.session_state.get("reveal") and choice is not None:
    st.divider()
    st.subheader("2 · Was steckt hinter der Wartezeit?")
    st.write("Die Anzahl der Personen ist nur ein Teil des Bildes. Artikel, erwartete Zahlarten, Erfahrung und Rahmenbedingungen liefern zusätzliche Hinweise.")
    display = scenario.copy()
    display["Stoßzeit"] = display["Stoßzeit"].map({1: "Ja", 0: "Nein"})
    display["Self-Checkout"] = display["Self-Checkout"].map({1: "Ja", 0: "Nein"})
    display["Wochentag"] = display["Wochentag"].map(dict(enumerate(["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"])))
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
    st.bar_chart(predictions.rename("Prognose in Sekunden"), horizontal=True, color="#000055")
    forecast = pd.DataFrame({"Prognose": predictions.map(fmt), "Untergrenze": (predictions - interval).clip(lower=0).map(fmt), "Obergrenze": (predictions + interval).map(fmt)})
    st.dataframe(forecast, use_container_width=True)
    st.caption(f"90%-Prognoseintervall aus separaten Kalibrierdaten; auf simulierten Testfällen liegen {coverage:.0%} der tatsächlichen Zeiten darin. Keine Garantie für einzelne Fälle.")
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
        st.bar_chart(importance.rename("Zusätzlicher Fehler in Sekunden"), horizontal=True, color="#000055")
        st.caption("Permutation Importance auf simulierten Testdaten; keine Kausalwirkung und keine Aussage über einen realen Supermarkt.")
    with st.expander("Welche Eingaben verwendet diese Prognose?"):
        st.write("Alle nachstehenden Werte gehen gemeinsam in die Vorhersage ein. Die Merkmalswichtigkeit oben beschreibt den durchschnittlichen Nutzen im Testdatensatz; sie ist kein individueller Zeitbeitrag und kein Kausalnachweis.")
        st.dataframe(display.loc[[choice]], use_container_width=True)
        st.caption("Stoßzeit wird für das Szenario manuell gesetzt. Wochentag und Uhrzeit sind zusätzliche Merkmale; das Modell kann auch wenig hilfreiche Merkmale erhalten.")
    with st.expander("Grenzen der Demo"):
        st.write("Die Daten wurden nach einer vereinfachten Formel erzeugt. In der Realität wären nicht alle Merkmale vorab sichtbar; insbesondere künftige Störungen und Zahlarten sind unsicher. Zahlarten und Altersprüfungen werden hier als geschätzte Anteile eingegeben; einzelne Ereignisse und Störungen bleiben zufällig. Self-Checkout ist in der Simulation bewusst ohne direkten Effekt enthalten. Für einen Praxiseinsatz braucht es verfügbare, hochwertige Daten, eine Prüfung auf echten Fällen und laufende Überwachung.")
    st.divider()
    st.subheader("5 · Wo ist Ihre Supermarktkasse?")
    st.write("Übertragen Sie das Prinzip auf einen wiederkehrenden Prozess in Ihrem Unternehmen:")
    st.markdown("- **Auftragsabwicklung:** Wann ist ein Auftrag fertig? Einflussgrößen sind etwa Positionen, Varianten und Rückfragen.\n- **Fertigung:** Wie lange dauert ein Auftrag? Losgröße, Material und Maschine können eine Rolle spielen.\n- **Logistik und Service:** Wie viel Personal oder Zeit wird benötigt? Historische Aufträge, Tageszeit und Erfahrung liefern mögliche Hinweise.")
    st.info("Workshop-Frage: Welche Entscheidung treffen Sie regelmäßig nach Erfahrung – und welche Daten könnten sie verbessern?")
else:
    st.info("Wählen Sie eine Kasse und decken Sie anschließend die Prognose auf.")

