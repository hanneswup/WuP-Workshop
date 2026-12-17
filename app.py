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
[data-testid="stMainBlockContainer"] {padding-top:4rem; box-sizing:border-box}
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
.checkout-card {background:#f1f3f9;border-top:4px solid #000055;padding:8px;box-sizing:border-box}
.checkout-card.selected {background:#e5eaf7;outline:2px solid #6688bb;outline-offset:-2px}
.checkout-label {font-size:1.05rem;font-weight:700;color:#000055}
.checkout-scene {padding-bottom:4px;border-bottom:3px solid #bbccee}
.checkout-queue {display:flex;flex-wrap:wrap;gap:4px}
.checkout-person {display:block;width:9px;height:13px;border-radius:5px 5px 2px 2px;background:#6688bb;position:relative;margin-top:7px}
.checkout-person:before {content:"";position:absolute;top:-6px;left:2px;width:5px;height:5px;border-radius:50%;background:#000055}
.checkout-count {font-size:.87rem;color:#43516e;margin-top:8px}
.checkout-result {font-size:.86rem;color:#000055;font-weight:700;margin-top:5px}
.checkout-image-scene {position:relative;margin:0;background:#f1f3f9;border:1px solid #d5daea}
.checkout-photo {display:block;width:100%;height:auto}
.checkout-overlays {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;position:absolute;inset:auto 8px 8px}
.checkout-overlays .checkout-card {background:rgba(255,255,255,.94)}
.checkout-overlays .checkout-card.selected {background:#e5eaf7}
.checkout-extra {margin-top:8px}
.checkout-fill {height:5px;background:#d5daea;margin-top:4px}
.checkout-fill span {display:block;height:100%;background:#287b72}
@media (max-width: 550px) {
  .checkout-overlays {position:static;gap:4px;padding:4px}
  .checkout-label,.checkout-count,.checkout-result {font-size:.8rem}
}

.live-store {container-type:inline-size;background:#efe2ca;border:1px solid #d5daea}
[data-testid="stMainBlockContainer"] {max-width:1050px}
.live-floor {position:relative;aspect-ratio:2;overflow:hidden;background:center/cover url("app/static/markt-sb.png")}
.live-lane {position:absolute;width:24%;height:100%;top:0;left:3%}
.live-lane:nth-child(2) {left:27%}
.live-lane:nth-child(3) {left:52%}
.live-lane:nth-child(4) {left:74%}
.live-belt {position:absolute;top:20%;height:10%;width:17cqw;left:3.5cqw}
.live-lane:last-child .live-belt {left:12cqw;top:24%;width:9cqw}
.live-lane:last-child .live-goods {animation:none}
.live-store .checkout-overlays {grid-template-columns:repeat(4,minmax(0,1fr))}
.live-store .checkout-card {border-radius:0 0 8px 8px}
.live-store .checkout-card:last-child {border-color:#087562}
.live-store .checkout-card.selected {outline:3px solid #287b72;background:#e6f6f1}
.live-store .checkout-count {margin-top:2px}
@media(max-width:600px){.live-store .checkout-overlays {grid-template-columns:repeat(2,minmax(0,1fr))}}
.live-goods {display:flex;justify-content:center;align-items:end;height:100%}
.live-goods i {flex:0 0 4.65cqw;height:4.65cqw;background:url("app/static/artikel.png") var(--gx) var(--gy)/200% 200% no-repeat;filter:drop-shadow(0 .18cqw .15cqw #0007)}
.live-goods i+i {margin-left:-.6cqw}
.checkout-items {display:flex;align-items:baseline;gap:.35em;color:#000055;font-size:1rem;font-weight:600;line-height:1.15}
.checkout-items strong {font-size:clamp(1.45rem,3.3cqw,2rem);font-variant-numeric:tabular-nums}
.shopper {position:absolute;aspect-ratio:2/3;background:url("app/static/kunden.png") var(--x) var(--y)/300% 200% no-repeat;filter:drop-shadow(.3cqw .5cqw .25cqw #46352555);transition:opacity .4s,transform .6s,top .6s,left .6s,width .6s;animation:arrive .55s backwards}
.shopper.away {opacity:0;transform:translateY(6cqw);animation:none}
.shopper i {position:absolute;top:19%;left:58%;width:24%;height:3%;background:linear-gradient(to right,#287b72 var(--load),white var(--load));border:1px solid white;border-radius:4px}
.live-store .checkout-overlays {position:static;padding:5px}
@keyframes arrive {from {opacity:0;transform:translateY(4cqw)}}
@keyframes scan {to {transform:translateX(-.65cqw)}}
.live-goods {animation:scan 2s ease-in-out infinite alternate}
@media (prefers-reduced-motion:reduce) {.shopper,.live-goods {animation:none;transition:none}}
</style>''', unsafe_allow_html=True)

EXTRA_FEATURES = {
    "Einkauf und Artikel": {
        "Sperrige Artikel (%)": (0, 40, 10, 5),
        "Wiegeartikel (%)": (0, 40, 10, 5),
        "Beschädigte Artikel (%)": (0, 15, 0, 1),
        "Artikel mit Scanproblem (%)": (0, 20, 5, 1),
        "Bereits gescannte Artikel (%)": (0, 60, 10, 5),
    },
    "Zahlung und Einpacken": {
        "Einkaufswagen-Füllstand (%)": (0, 100, 50, 5),
        "Bonuskarte (%)": (0, 100, 30, 5),
        "Einpackzeit je Einkauf (Sek.)": (5, 45, 15, 5),
        "Taschen je Einkauf": (0, 6, 2, 1),
        "Kunden mit Unterstützungsbedarf (%)": (0, 50, 5, 5),
        "Kunden mit Kind (%)": (0, 60, 15, 5),
        "Zahlungsstörung (%)": (0, 30, 5, 5),
    },
    "Kasse und Ablauf": {
        "Platz zum Einpacken": (1, 3, 2, 1),
        "Weg zur neu öffnenden Kasse (m)": (0, 30, 10, 5),
    },
}
FEATURES = [
    "Kunden", "Artikel gesamt", "Barzahlungsanteil (%)", "Erfahrung",
    "Stoßzeit", "Wochentag", "Uhrzeit", "Offene Kassen", "SB-Kasse",
    "Aktionsartikel (%)", "Altersprüfung (%)", "Neue Kasse öffnet",
    *(name for group in EXTRA_FEATURES.values() for name in group),
]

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
    self_checkout = rng.binomial(1, .30, n)
    opening = rng.binomial(1, .25, n)
    promotions = rng.integers(0, 61, n)
    age_checks = rng.integers(0, 31, n)
    extra = {
        name: rng.integers(low, high + 1, n)
        for group in EXTRA_FEATURES.values()
        for name, (low, high, _, _) in group.items()
    }
    walk = extra["Weg zur neu öffnenden Kasse (m)"] * opening
    extra["Weg zur neu öffnenden Kasse (m)"] = walk
    switching = rng.binomial(customers - 1, opening * (.45 - .012 * walk))
    remaining = customers - switching
    unscanned = np.rint(
        items * (1 - extra["Bereits gescannte Artikel (%)"] / 100)
        * remaining / customers
    ).astype(int)
    cash_events = rng.binomial(remaining, cash / 100)
    checks = rng.binomial(remaining, age_checks / 100)
    weighed = rng.binomial(unscanned, extra["Wiegeartikel (%)"] / 100)
    damaged = rng.binomial(unscanned, extra["Beschädigte Artikel (%)"] / 100)
    scan_issues = rng.binomial(unscanned, extra["Artikel mit Scanproblem (%)"] / 100)
    bonus = rng.binomial(remaining, extra["Bonuskarte (%)"] / 100)
    assisted = rng.binomial(remaining, extra["Kunden mit Unterstützungsbedarf (%)"] / 100)
    with_child = rng.binomial(remaining, extra["Kunden mit Kind (%)"] / 100)
    payment_issues = rng.binomial(remaining, extra["Zahlungsstörung (%)"] / 100)
    scanning = unscanned * (
        3.6 - .35 * experience * (1 - self_checkout) + .35 * peak
        + .004 * promotions + .015 * extra["Sperrige Artikel (%)"]
        + .006 * extra["Einkaufswagen-Füllstand (%)"]
    )
    packing = remaining * (
        extra["Einpackzeit je Einkauf (Sek.)"] + 2 * extra["Taschen je Einkauf"]
    ) * (1.25 - .15 * extra["Platz zum Einpacken"] + .10 * self_checkout)
    duration = (
        scanning + packing + remaining * (10 + 1.5 * peak + 5 / open_lanes)
        + cash_events * 9 + checks * (18 + 14 * self_checkout)
        + weighed * (5 + 2 * self_checkout) + damaged * 24 + scan_issues * 12
        + bonus * 6 + assisted * 14 + with_child * 7 + payment_issues * 25
        + rng.normal(0, 12 + 2 * customers, n)
    )
    data = pd.DataFrame({"Kunden": customers, "Artikel gesamt": items,
                         "Barzahlungsanteil (%)": cash, "Erfahrung": experience,
                         "Stoßzeit": peak, "Wochentag": weekday, "Uhrzeit": hour,
                         "Offene Kassen": open_lanes, "SB-Kasse": self_checkout,
                         "Aktionsartikel (%)": promotions, "Altersprüfung (%)": age_checks,
                         "Neue Kasse öffnet": opening, **extra})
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
    day_count = 80
    day_model = RandomForestRegressor(**model.get_params())
    day_model.fit(X_train.iloc[:day_count], y_train.iloc[:day_count])
    learning = pd.DataFrame({
        "Trainingsbeispiele": [day_count, len(X_train)],
        "Mittlerer Fehler (Sek.)": [
            mean_absolute_error(y_test, day_model.predict(X_test)),
            mean_absolute_error(y_test, pred),
        ],
    }, index=["1 Tag", "1 Jahr"])
    # Fit a simple reference rule using training data only.
    slope, intercept = np.polyfit(X_train["Kunden"], y_train, 1)
    baseline = intercept + slope * X_test["Kunden"]
    residuals = np.abs(y_cal - model.predict(X_cal))
    # Split-conformal interval, calibrated without using test cases.
    q = np.quantile(residuals, min(1, np.ceil((len(residuals) + 1) * .9) / len(residuals)), method="higher")
    coverage = np.mean(np.abs(y_test - pred) <= q)
    return model, learning, mean_absolute_error(y_test, baseline), q, coverage, X_test, y_test


@st.cache_data(show_spinner="Merkmalswichtigkeit wird berechnet …")
def feature_importance():
    model, _, _, _, _, X_test, y_test = train_model()
    result = permutation_importance(
        model, X_test, y_test, n_repeats=5, random_state=21,
        scoring="neg_mean_absolute_error", n_jobs=1,
    )
    return pd.Series(result.importances_mean, index=FEATURES).sort_values()

def fmt(seconds):
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d} min"


def animated_lane(row, show_carts):
    count = int(row["Kunden"])
    load = int(row["Einkaufswagen-Füllstand (%)"])
    gauge = f'<i style="--load:{load}%"></i>' if show_carts else ""
    total = int(row["Artikel gesamt"])
    limit = 2 if row["SB-Kasse"] else 4
    products = [(i + "ABCD".index(row.name)) % 4 for i in range(min(limit, 1 + (total - 1) // 14))]
    goods = "".join(
        f'<i style="--gx:{product % 2 * 100}%;--gy:{product // 2 * 100}%"></i>'
        for product in products
    )
    people = []
    size = min(12, 17 - count * 1.2)
    step = min(12, (34 - size * 1.5) / max(1, count - 1))
    for i in range(8):
        state = "" if i < count else " away"
        sprite = (i + (0, 2, 4, 1)["ABCD".index(row.name)]) % 6
        offset = (1 if i % 2 else -1) * min(3, (count - 1) * .68)
        people.append(
            f'<div class="shopper{state}" style="top:{15.4 + i * step:.2f}cqw;'
            f'left:{12 - size / 2 + offset:.2f}cqw;width:{size:.2f}cqw;'
            f'--x:{sprite % 3 * 50}%;--y:{sprite // 3 * 100}%">{gauge}</div>'
        )
    return (
        '<div class="live-lane" aria-hidden="true">'
        f'<div class="live-belt"><div class="live-goods">{goods}</div></div>'
        + "".join(people) + "</div>"
    )


def checkout_card(lane, row, show_carts, prediction, recommended):
    count = int(row["Kunden"])

    selected = " selected" if st.session_state.get("choice") == lane else ""
    label = lane_title(lane)
    cart = ""
    if show_carts:
        fill = int(row["Einkaufswagen-Füllstand (%)"])
        cart = (
            f'<div class="checkout-count">Ø Wagenfüllung {fill} %</div>'
            f'<div class="checkout-fill" aria-hidden="true"><span style="width:{fill}%"></span></div>'
        )
    result = ""
    if prediction is not None:
        result = f'<div class="checkout-result">Prognose: {fmt(prediction)}</div>'
        if recommended:
            result += '<div class="checkout-result">Modell-Empfehlung</div>'
    return (
        f'<div class="checkout-card{selected}"><div class="checkout-label">{label}</div>'
        f'<div class="checkout-items"><strong>{int(row["Artikel gesamt"])}</strong> Artikel</div>'
        f'<div class="checkout-count">{count} {"Person" if count == 1 else "Personen"} vor Ihnen</div>{cart}{result}</div>'
    )


st.image("assets/wieselhuber-logo.jpeg", width=260)
st.markdown('<div class="tag">PROCESS EXCELLENCE · MACHINE LEARNING ERLEBEN</div>', unsafe_allow_html=True)
st.title("Welche Kasse ist schneller?")
st.caption("Wählen Sie eine Kasse und decken Sie die Prognose auf. Alle Werte sind simuliert.")


def lane_title(lane):
    number = "ABCD".index(lane) + 1
    return "SB-Kasse 4 · D" if lane == "D" else f"Kasse {number} · {lane}"


defaults = {
    "A": (5, 45, 30, 3, 10, 5, 55),
    "B": (4, 32, 25, 4, 15, 5, 45),
    "C": (3, 48, 40, 2, 20, 10, 80),
    "D": (6, 24, 10, 5, 5, 0, 25),
}


def announce(index):
    if st.session_state.get("checkout_sound") and st.session_state.get("audio_mode") == "Interaktiv":
        st.session_state.audio_clip = index
        st.session_state.audio_sequence = st.session_state.get("audio_sequence", 0) + 1


def choose_lane(lane):
    st.session_state.choice = lane
    if lane == "D":
        announce(0)


def opening_changed():
    if st.session_state.lane_opening:
        announce(3)


def clear_clip():
    st.session_state.pop("audio_clip", None)


sound, player = st.columns([1, 2])
with sound:
    play_sound = st.toggle("Kassenton", key="checkout_sound", on_change=clear_clip)
    if play_sound:
        mode = st.selectbox("Durchsagen", ["Interaktiv", "Regelmäßig", "Aus"],
                            key="audio_mode", on_change=clear_clip)
if play_sound:
    with player:
        track = "markt-durchsagen.wav" if mode == "Regelmäßig" else "kassenton.wav"
        st.audio(f"static/{track}", format="audio/wav", loop=True, autoplay=True)
    if mode == "Interaktiv":
        action = st.radio("Art der Durchsage", ["Personal rufen", "Kassenöffnung ansagen"],
                          horizontal=True, key="audio_action", on_change=clear_clip)
        prefix = "team" if action == "Personal rufen" else "kasse"
        for number, (lane, col) in enumerate(zip(defaults, st.columns(4)), start=1):
            col.button(lane_title(lane), key=f"audio_{prefix}_{number}", on_click=announce,
                       args=(f"{prefix}-{number}",), use_container_width=True)
        if prefix == "team":
            with st.expander("Personalrufe mit eigener Stimme aufnehmen"):
                st.caption("Die Aufnahmen ersetzen die Computerstimme für diese Sitzung. Beim Zurücksetzen werden sie gelöscht.")
                for number, lane in enumerate(defaults, start=1):
                    recording = st.audio_input(lane_title(lane), key=f"voice_input_{number}")
                    if recording is not None:
                        st.session_state[f"audio_voice_{number}"] = recording.getvalue()
                    if f"audio_voice_{number}" in st.session_state:
                        st.caption(f"{lane_title(lane)} · Eigene Stimme aktiv")
                if st.button("Alle Aufnahmen entfernen"):
                    for n in range(1, 5):
                        st.session_state.pop(f"audio_voice_{n}", None)
                        st.session_state.pop(f"voice_input_{n}", None)
                    clear_clip()
                    st.rerun()
        with st.expander("Weitere Durchsagen"):
            topics = ["SB-Hinweis", "Backabteilung", "Pfandbon", "Weitere Kasse"]
            for i, col in enumerate(st.columns(4)):
                col.button(topics[i], key=f"audio_play_{i}", on_click=announce, args=(i,), use_container_width=True)
        if "audio_clip" in st.session_state:
            clip = st.session_state.audio_clip
            with st.container(key=f"announcement_{st.session_state.audio_sequence}"):
                source = f"static/ansage-{clip}.wav"
                if str(clip).startswith("team-"):
                    source = st.session_state.get(f"audio_voice_{clip[-1]}", source)
                st.audio(source, format="audio/wav", autoplay=True)
scene_area = st.container()
st.markdown("#### Warteschlangen anpassen")
quick = {}
for col, (lane, values) in zip(st.columns(4), defaults.items()):
    with col:
        st.markdown(f"**{lane_title(lane)}**")
        quick[lane] = (
            st.number_input("Personen", 1, 8, values[0], key=f"lane_{lane}_customers"),
            st.number_input("Artikel gesamt", 3, 160, values[1], key=f"lane_{lane}_items"),
        )
show_carts = st.checkbox("Wagenfüllstand anzeigen", key="choice_show_carts")
st.caption("An Kasse D scannen die Kunden selbst. Weitere Einstellungen finden Sie in der Seitenleiste.")

with st.sidebar:
    st.header("Ihr Szenario")
    st.write("Passen Sie die vier Warteschlangen an. Die Zahlen beschreiben jeweils die gesamte Schlange vor Ihnen.")
    def reset_example():
        for key in list(st.session_state):
            if key.startswith(("lane_", "choice", "reveal", "checkout_sound", "audio_", "voice_input_")):
                del st.session_state[key]

    st.button("Beispiel zurücksetzen", use_container_width=True, on_click=reset_example)
    st.subheader("Rahmenbedingungen")
    weekday = st.selectbox("Wochentag", range(7), format_func=lambda x: ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"][x], index=5, key="lane_weekday")
    hour = st.slider("Uhrzeit", 8, 20, 17, format="%d Uhr", key="lane_hour")
    peak = st.checkbox("Stoßzeit", value=(16 <= hour <= 19 or weekday == 5), key="lane_peak", help="Manuelle Einschätzung für das aktuelle Szenario.")
    open_lanes = st.slider("Geöffnete Kassen", 1, 8, 4, key="lane_open")
    opening = st.checkbox("Eine zusätzliche Kasse öffnet", key="lane_opening", on_change=opening_changed)
    rows = []
    for lane, values in defaults.items():
        with st.expander(lane_title(lane)):
            customers, items = quick[lane]
            cash = st.slider("Erwarteter Barzahlungsanteil (%)", 0, 80, values[2], 5, key=f"lane_{lane}_cash")
            experience = values[3] if lane == "D" else st.slider("Erfahrung der Kassenkraft", 1, 5, values[3], key=f"lane_{lane}_experience", help="1 = gering, 5 = hoch")
            promotions = st.slider("Aktionsartikel (%)", 0, 60, values[4], 5, key=f"lane_{lane}_promotions")
            checks = st.slider("Erwarteter Anteil mit Altersprüfung (%)", 0, 30, values[5], 5, key=f"lane_{lane}_checks")
            self_checkout = lane == "D"
            row = {
                "Kunden": customers, "Artikel gesamt": items,
                "Barzahlungsanteil (%)": cash, "Erfahrung": experience,
                "Stoßzeit": int(peak), "Wochentag": weekday, "Uhrzeit": hour,
                "Offene Kassen": open_lanes, "SB-Kasse": int(self_checkout),
                "Aktionsartikel (%)": promotions, "Altersprüfung (%)": checks,
                "Neue Kasse öffnet": int(opening),
            }
            for group, fields in EXTRA_FEATURES.items():
                st.markdown(f"**{group}**")
                for name, (low, high, default, step) in fields.items():
                    if name == "Weg zur neu öffnenden Kasse (m)" and not opening:
                        row[name] = 0
                        continue
                    if name == "Einkaufswagen-Füllstand (%)":
                        default = values[6]
                    row[name] = st.slider(
                        name, low, high, default, step, key=f"lane_{lane}_{name}",
                        help="1 = eng, 3 = großzügig" if name == "Platz zum Einpacken" else None,
                    )
            rows.append(row)

scenario = pd.DataFrame(rows, columns=FEATURES, index=list(defaults))
scenario.index.name = "Kasse"
revealed = st.session_state.get("reveal", False)
predictions = {}
fastest = None
if revealed:
    model, learning, rule_error, interval, coverage, _, _ = train_model()
    predictions = pd.Series(model.predict(scenario), index=scenario.index)
    fastest = predictions.idxmin()
cards = {
    lane: checkout_card(lane, row, show_carts, predictions.get(lane), lane == fastest)
    for lane, row in scenario.iterrows()
}
with scene_area:
    lanes = "".join(animated_lane(row, show_carts) for _, row in scenario.iterrows())
    st.markdown(
        f'<div class="live-store"><div class="live-floor">{lanes}</div>'
        f'<div class="checkout-overlays">{"".join(cards.values())}</div></div>',
        unsafe_allow_html=True,
    )
    if opening:
        st.caption("Eine weitere Kasse öffnet. Die Prognose berücksichtigt mögliche Wechsel dorthin.")
    choice = st.session_state.get("choice")
    for col, lane in zip(st.columns(4), scenario.index):
        col.button(
            ("✓ " if choice == lane else "") + lane_title(lane),
            key=f"choose_{lane}", use_container_width=True,
            type="primary" if choice == lane else "secondary",
            on_click=choose_lane, args=(lane,),
        )
    st.button(
        "Prognose ausblenden" if revealed else "Prognose aufdecken",
        type="primary", disabled=choice is None, use_container_width=True,
        on_click=st.session_state.update, kwargs={"reveal": not revealed},
    )

with st.expander("Originalbild mit drei Kassen"):
    st.image("static/Bild.png")

if st.session_state.get("reveal") and choice is not None:
    st.divider()
    st.subheader("2 · Was steckt hinter der Wartezeit?")
    st.write("Die Anzahl der Personen ist nur ein Teil des Bildes. Artikel, erwartete Zahlarten, Erfahrung und Rahmenbedingungen liefern zusätzliche Hinweise.")
    display = scenario.copy()
    for column in ("Stoßzeit", "SB-Kasse", "Neue Kasse öffnet"):
        display[column] = display[column].map({1: "Ja", 0: "Nein"})
    display["Wochentag"] = display["Wochentag"].map(dict(enumerate(["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"])))
    st.dataframe(display, use_container_width=True)
    st.caption("Erfahrung: 1 = gering, 5 = hoch. Die Simulation fasst mehrere Prozessschritte zu einer Wartezeit zusammen.")

    st.subheader("3 · Das Modell macht eine Prognose")
    shortest = scenario["Kunden"].idxmin()
    c1, c2, c3 = st.columns(3)
    c1.metric("Ihre Wahl", lane_title(choice), fmt(predictions[choice]))
    c2.metric("Wenigste Personen", lane_title(shortest), fmt(predictions[shortest]))
    c3.metric("Modell-Empfehlung", lane_title(fastest), fmt(predictions[fastest]))
    if choice == fastest:
        st.success("Ihre Wahl liegt auch nach der Modellprognose vorne.")
    else:
        st.info(f"Das Modell schätzt {lane_title(fastest)} gegenüber Ihrer Wahl um {fmt(predictions[choice] - predictions[fastest])} schneller ein.")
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
    m1.metric("Mittlerer Fehler · Modell", f"{learning.loc['1 Jahr', 'Mittlerer Fehler (Sek.)']:.0f} Sek.")
    m2.metric("Mittlerer Fehler · Personen-Regel", f"{rule_error:.0f} Sek.")
    st.caption("Mittlerer absoluter Fehler auf denselben simulierten Testfällen. Die Vergleichsregel schätzt die Zeit nur anhand der Personenzahl; beide Verfahren wurden ausschließlich mit Trainingsdaten angepasst.")
    with st.expander("Was bringen Daten aus einem Jahr statt aus einem Tag?"):
        st.dataframe(learning.round(1), use_container_width=True)
        st.bar_chart(learning["Mittlerer Fehler (Sek.)"], color="#000055")
        st.caption("Beide Modelle werden an denselben Testfällen gemessen. Die Zeiträume stehen hier für zwei simulierte Trainingsmengen. Für echte Zeiträume wären auch saisonale Unterschiede und Prozessänderungen zu prüfen.")
    with st.expander("Welche Merkmale sind für das Modell hilfreich?"):
        st.write("Für jedes Merkmal werden im Testdatensatz die Werte vertauscht. Je stärker dadurch der mittlere Fehler steigt, desto wichtiger war das Merkmal für dieses Modell.")
        if st.checkbox("Merkmalswichtigkeit anzeigen", key="reveal_importance"):
            importance = feature_importance()
            st.bar_chart(importance.rename("Zusätzlicher Fehler in Sekunden"), horizontal=True, color="#000055")
        st.caption("Permutation Importance auf simulierten Testdaten; keine Kausalwirkung und keine Aussage über einen realen Supermarkt.")
    with st.expander("Welche Eingaben verwendet diese Prognose?"):
        st.write("Alle nachstehenden Werte gehen gemeinsam in die Vorhersage ein. Die Merkmalswichtigkeit oben beschreibt den durchschnittlichen Nutzen im Testdatensatz; sie ist kein individueller Zeitbeitrag und kein Kausalnachweis.")
        st.dataframe(display.loc[[choice]], use_container_width=True)
        st.caption("Stoßzeit wird für das Szenario manuell gesetzt. Wochentag und Uhrzeit sind zusätzliche Merkmale; das Modell kann auch wenig hilfreiche Merkmale erhalten.")
    with st.expander("Grenzen der Demo"):
        st.write("Die Formel simuliert erwartete Anteile wie Barzahlungen oder Scanprobleme als einzelne zufällige Ereignisse. An SB-Kassen setzt die Demo andere Scan- und Freigabezeiten an. Öffnet eine zusätzliche Kasse, wechseln einige Wartende mit einer entfernungsabhängigen Wahrscheinlichkeit. Die Einpackzeit und der Unterstützungsbedarf sind direkte Schätzwerte. Im Betrieb müsste geprüft werden, welche Angaben vor der Prognose verfügbar sind und wie gut das Modell mit echten Daten funktioniert.")
    st.divider()
    st.subheader("5 · Wo ist Ihre Supermarktkasse?")
    st.write("Übertragen Sie das Prinzip auf einen wiederkehrenden Prozess in Ihrem Unternehmen:")
    st.markdown("- **Auftragsabwicklung:** Wann ist ein Auftrag fertig? Einflussgrößen sind etwa Positionen, Varianten und Rückfragen.\n- **Fertigung:** Wie lange dauert ein Auftrag? Losgröße, Material und Maschine können eine Rolle spielen.\n- **Logistik und Service:** Wie viel Personal oder Zeit wird benötigt? Historische Aufträge, Tageszeit und Erfahrung liefern mögliche Hinweise.")
    st.info("Workshop-Frage: Welche Entscheidung treffen Sie regelmäßig nach Erfahrung – und welche Daten könnten sie verbessern?")
else:
    st.info("Wählen Sie eine Kasse und decken Sie anschließend die Prognose auf.")

