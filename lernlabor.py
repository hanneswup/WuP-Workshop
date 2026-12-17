"""Interactive explanations for the fitted checkout regressor."""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


def path_for(tree, x, names):
    node = 0
    steps = []
    while tree.children_left[node] != -1:
        j = tree.feature[node]
        limit = tree.threshold[node]
        left = x[j] <= limit
        child = tree.children_left[node] if left else tree.children_right[node]
        before = float(tree.value[node, 0, 0])
        after = float(tree.value[child, 0, 0])
        steps.append((names[j], x[j], limit, left, before, after,
                      int(tree.weighted_n_node_samples[child]),
                      tuple((int(tree.weighted_n_node_samples[c]), float(tree.value[c, 0, 0]))
                            for c in (tree.children_left[node], tree.children_right[node]))))
        node = child
    return steps


def explain(model, row):
    x = row.to_numpy(dtype=np.float32)
    changes = pd.Series(0., index=row.index)
    paths, starts, ends = [], [], []
    for estimator in model.estimators_:
        tree = estimator.tree_
        steps = path_for(tree, x, row.index)
        paths.append(steps)
        starts.append(tree.value[0, 0, 0])
        ends.append(steps[-1][5] if steps else starts[-1])
        for name, _, _, _, before, after, _, _ in steps:
            changes[name] += after - before
    return paths, np.array(starts), np.array(ends), changes / len(paths)


@st.cache_data(show_spinner="Die Bäume üben mit den ausgewählten Beispielen …")
def experiment(data, count, trees, features):
    train, test = train_test_split(data, test_size=.25, random_state=21)
    train, _ = train_test_split(train, test_size=.25, random_state=22)
    sample = train.iloc[:count]
    forest = RandomForestRegressor(n_estimators=trees, min_samples_leaf=3, random_state=21, n_jobs=1)
    target = "Wartezeit (Sek.)"
    forest.fit(sample[list(features)], sample[target])
    return mean_absolute_error(test[target], forest.predict(test[list(features)]))



def show_algorithm(scenario, lane_title):
    st.subheader("2 · Was ist ein Algorithmus?")
    st.write("Ein Algorithmus ist eine genaue Anleitung. Sie legt Schritt für Schritt fest, wie aus Informationen ein Ergebnis wird.")
    st.markdown("""<style>
    .algo-flow{display:flex;align-items:center;gap:6px;color:#12174c;text-align:center;margin:10px 0}
    .algo-flow>div{flex:1;min-width:0;background:#f0f3fa;padding:14px 4px;border-radius:10px;overflow-wrap:anywhere}
    .algo-flow strong{display:block;font-size:1.13rem;line-height:1.3}
    .algo-flow small{display:block;font-size:.86rem;color:#495775}
    .algo-flow .win,.algo-win{background:#def4ec;color:#095c50}
    .algo-flow .pic{font-size:2rem;line-height:1.4}
    .algo-lanes{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:12px 0}
    .algo-lanes>div{padding:10px;border:1px solid #d2dbe7;border-radius:9px}
    .algo-lanes .win{border:2px solid #117264;background:#e5f6ef;color:#095c50}
    .algo-meter{background:#dce4ef;border-radius:6px;overflow:hidden;margin:7px 0}
    .algo-meter div{height:10px;background:#627eb8;border-radius:6px}
    .win .algo-meter div{background:#117264}
    .algo-win{text-align:center;border-radius:9px;padding:12px;font-size:1.15rem}
    .algo-root{margin:auto;max-width:440px;text-align:center;border-radius:10px;background:#101951;color:white;padding:13px}
    .algo-fork{margin:auto;width:50%;height:22px;border:2px solid #8294ae;border-bottom:none;border-radius:8px 8px 0 0}
    @media(max-width:600px){.algo-lanes{grid-template-columns:repeat(2,1fr)}.algo-flow strong{font-size:.87rem}.algo-flow small{font-size:.76rem}}
    </style>""", unsafe_allow_html=True)
    rule = st.radio("Welche Regel soll gelten?", ["Wenigste Personen", "Wenigste Artikel"], horizontal=True, key="learn_rule")
    people = rule == "Wenigste Personen"
    field, unit = ("Kunden", "Personen") if people else ("Artikel gesamt", "Artikel")
    values = scenario[field].astype(int)
    winner = values.idxmin()
    st.markdown(f'<div class="algo-flow"><div><span class="pic">{"👥" if people else "🛒"}</span><strong>1. Zählen</strong><small>{unit} je Kasse</small></div>→'
                f'<div><span class="pic">🔎</span><strong>2. Vergleichen</strong><small>Kleinste Zahl suchen</small></div>→'
                f'<div class="win"><span class="pic">✓</span><strong>3. Auswählen</strong><small>{lane_title(winner)}</small></div></div>', unsafe_allow_html=True)
    boxes = []
    for lane, amount in values.items():
        name = "Person" if people and amount == 1 else unit
        boxes.append(f'<div class="{"win" if lane == winner else ""}"><b>{lane_title(lane)}</b>'
                     f'<div class="algo-meter"><div style="width:{100*amount/values.max():.2f}%"></div></div>'
                     f'{amount} {name} {"✓" if lane == winner else ""}</div>')
    st.markdown('<div class="algo-lanes">' + "".join(boxes) + '</div>', unsafe_allow_html=True)
    if (values == values.min()).sum() > 1:
        st.caption("Bei Gleichstand wählen wir die erste passende Kasse von links.")
    a, b = scenario["Kunden"].idxmin(), scenario["Artikel gesamt"].idxmin()
    if a != b:
        st.write(f"**Wechseln Sie die Regel.** Bei {lane_title(a)} stehen die wenigsten Personen. Bei {lane_title(b)} sind es die wenigsten Artikel. Welche Schlange ist wohl schneller?")
    else:
        st.write(f"Beide Regeln wählen **{lane_title(a)}**. Erhöhen Sie oben die Artikelzahl dieser Kasse und vergleichen Sie erneut.")
    st.info("Eine Person mit vollem Wagen kann länger brauchen als zwei mit je einem Brot. Wie können wir beides berücksichtigen?")
    st.markdown("#### Wie lernt ein Computer eine Regel?")
    st.markdown('<div class="algo-flow"><div><span class="pic">🧾</span><strong>Beispiele</strong><small>Was lag im Wagen? Wie lange dauerte es?</small></div>→'
                '<div><span class="pic">🌱</span><strong>Lernen</strong><small>Welche Fragen trennen kurze und lange Wartezeiten?</small></div>→'
                '<div class="win"><span class="pic">⏱</span><strong>Schätzen</strong><small>Wie lange dauert es heute?</small></div></div>', unsafe_allow_html=True)
    st.write("Beim ersten Spiel haben wir die Regel vorgegeben. Beim maschinellen Lernen findet der Computer Regeln in Beispielen. In dieser Demo sind die Einkäufe und Wartezeiten simuliert.")


def show_tree(paths, starts, ends, fmt, lane):
    st.markdown("#### Ein Baum stellt Ja-Nein-Fragen")
    st.write("Stellen Sie sich vor, Sie sortieren alte Kassenbons in zwei Stapel. Jede Frage teilt einen Stapel weiter. Am Ende nehmen wir die durchschnittliche Wartezeit der passenden Beispiele.")
    i = st.slider("Welchen Baum möchten Sie ausprobieren?", 1, len(paths), 1, key="learn_tree") - 1
    steps = paths[i]
    n = st.slider("Frage auf dem Weg zur Prognose", 1, len(steps), 1, key=f"learn_step_{lane}_{i}") - 1
    name, value, limit, left, before, after, cases, branches = steps[n]
    st.progress((n + 1) / len(steps), text=f"Frage {n+1} von {len(steps)} · bisherige Schätzung {fmt(before)}")
    if name in ("SB-Kasse", "Stoßzeit", "Neue Kasse öffnet"):
        question = {"SB-Kasse": "Ist es eine bediente Kasse?", "Stoßzeit": "Ist es außerhalb der Stoßzeit?", "Neue Kasse öffnet": "Bleiben wir ohne zusätzliche Kasse?"}[name]
        observed = f"{name} · {'Ja' if value else 'Nein'}"
    else:
        question = {"Artikel gesamt": f"Sind es höchstens {int(limit)} Artikel?",
                    "Kunden": f"Warten höchstens {int(limit)} Personen?"}.get(name, f"{name} · höchstens {int(limit)}?")
        observed = f"Ihre Kasse · {value:g}"
    st.markdown(f'<div class="algo-root"><b>{question}</b><br>{observed}</div>'
                '<div style="margin:auto;width:2px;height:14px;background:#8294ae"></div>'
                '<div class="algo-fork"></div>'
                '<div style="display:flex;justify-content:space-around"><b>Ja</b><b>Nein</b></div>', unsafe_allow_html=True)
    answer = st.radio("Welchen Weg nimmt der Baum?", ["Ja", "Nein"], index=None, horizontal=True,
                      key=f"learn_answer_{lane}_{i}_{n}_{value}_{limit}")
    if answer is not None:
        for col, (count, avg), yes in zip(st.columns(2), branches, (True, False)):
            selected = yes == left
            color = "#146959" if selected else "#52637d"
            bg = "#e5f6ef" if selected else "#f2f4f8"
            direction = "↙ Ja" if yes else "↘ Nein"
            col.markdown(
                f'<div style="border-top:4px solid {color};background:{bg};padding:14px;color:{color}">'
                f'<b>{direction} {" · Ihr Weg" if selected else ""}</b><br>'
                f'<strong style="font-size:1.45rem">{fmt(avg)}</strong><br>{count} Beispiele</div>',
                unsafe_allow_html=True,
            )
        correct = (answer == "Ja") == left
        feedback = st.success if correct else st.warning
        feedback(f"{'Richtig!' if correct else 'Noch einmal nachsehen.'} {value:g} {'≤' if left else '>'} {limit:g}. "
                 f"Im gewählten Zweig bleiben {cases} Trainingsbeispiele einschließlich Wiederholungen. "
                 f"Ihr Mittelwert ergibt {fmt(after)} ({after-before:+.1f} Sek.).")
    st.markdown(f'<div class="algo-win">Nach {len(steps)} Fragen schätzt Baum {i+1} <b>{fmt(ends[i])}</b>.</div>', unsafe_allow_html=True)
    with st.expander("Wie wählt der Baum seine Fragen?"):
        st.write("Beim Lernen probiert der Baum viele Fragen aus. Er bevorzugt die Frage, nach der sich die Wartezeiten innerhalb der beiden Gruppen am stärksten ähneln. Dazu vergleicht er die Summe der quadrierten Abweichungen vom jeweiligen Gruppenmittel.")
        st.caption("Die Antworten im Spiel ändern den trainierten Baum nicht. Für Wochentage steht 0 für Montag und 6 für Sonntag.")
    with st.expander("Den gesamten Entscheidungsweg aufdecken"):
        st.dataframe(pd.DataFrame([{
            "Frage": f"{f} ≤ {t:g}?", "Wert": f"{v:g}", "Antwort": "Ja" if l else "Nein",
            "Beispiele": k, "Änderung (s)": round(b-a, 1), "Schätzung": fmt(b)
        } for f, v, t, l, a, b, k, _ in steps]), hide_index=True, use_container_width=True)
        st.write(f"Baum {i+1} startet bei **{fmt(starts[i])}**. Am Ende des Weges, im sogenannten Blatt, ergibt der Durchschnitt der {steps[-1][6]} dort gelandeten Trainingsbeispiele **{fmt(ends[i])}**.")


def show_forest(ends, fmt):
    st.markdown("#### Wie wird aus vielen Bäumen eine Zeit?")
    st.write("Viele Entscheidungsbäume bilden zusammen einen **Random Forest**. Jeder Baum lernt mit einer etwas anderen, zufällig gezogenen Auswahl von Beispielen. Alle schätzen die Zeit für dieselbe Kasse.")
    k = st.select_slider("Wie viele Bäume dürfen mitrechnen?", [1, 2, 3, 5, 10, 25, 50, 100], value=3, key="learn_votes")
    votes = ends[:k]
    trees = "".join(f'<div><span class="pic">🌳</span><small>Baum {i+1}</small><strong>{fmt(v)}</strong></div>' for i, v in enumerate(votes[:3]))
    if k > 3:
        trees += f'<div><strong>+ {k-3}</strong><small>weitere Bäume</small></div>'
    st.markdown(f'<div class="algo-flow">{trees}</div><div style="text-align:center">↓</div>'
                f'<div class="algo-win">Durchschnitt aus {k} {"Baum" if k == 1 else "Bäumen"} · <b>{fmt(votes.mean())}</b></div>', unsafe_allow_html=True)
    st.write(f"Jeder Baum zählt gleich viel. Die App verwendet alle 100 Bäume und kommt auf **{fmt(ends.mean())}**.")
    with st.expander("Rechnung und Verlauf ansehen"):
        total = " + ".join(f"{v:.1f}" for v in votes) if k <= 5 else f"{votes.sum():.1f}"
        st.write(f"({total}) ÷ {k} ≈ **{votes.mean():.1f} Sekunden**")
        if k > 1:
            history = pd.DataFrame({
                "Einzelner Baum": votes,
                "Bisheriger Mittelwert": np.cumsum(votes)/np.arange(1, k+1),
            }, index=pd.RangeIndex(1, k+1, name="Baum"))
            st.line_chart(history, height=225)
        else:
            st.info("Mit einem Baum entscheidet eine einzige Schätzung. Ziehen Sie den Regler nach rechts und beobachten Sie den Mittelwert.")
    st.caption("Mehr Bäume können einzelne Ausreißer ausgleichen. Auch ein stabiler Mittelwert kann danebenliegen. Wie gut er ist, zeigen erst unbekannte Fälle.")


# Each comparison starts from the same queue. Steps are examples, not fitted weights.
def time_trials(row, model, extra):
    limits = {
        "Kunden": (1, 8, 1), "Artikel gesamt": (3, 160, 10),
        "Barzahlungsanteil (%)": (0, 80, 10), "Erfahrung": (1, 5, 1),
        "Stoßzeit": (0, 1, 1), "Wochentag": (0, 6, 1), "Uhrzeit": (8, 20, 1),
        "Offene Kassen": (1, 8, 1), "SB-Kasse": (0, 1, 1),
        "Aktionsartikel (%)": (0, 60, 10), "Altersprüfung (%)": (0, 30, 10),
        "Neue Kasse öffnet": (0, 1, 1),
    }
    for fields in extra.values():
        for key, (low, high, _, step) in fields.items():
            limits[key] = (low, high, max(10, step) if key.endswith("(%)") else step)
    limits["Beschädigte Artikel (%)"] = (0, 15, 5)
    labels = {
        "Kunden": "Personen vor Ihnen", "Erfahrung": "Erfahrung der Kassenkraft",
        "Barzahlungsanteil (%)": "Barzahlungen", "Einpackzeit je Einkauf (Sek.)": "Einpackzeit je Einkauf",
        "Bereits gescannte Artikel (%)": "Schon gescannt",
        "Weg zur neu öffnenden Kasse (m)": "Weg zur neuen Kasse",
    }
    def describe(key, v):
        if key in ("Stoßzeit", "Neue Kasse öffnet", "SB-Kasse"):
            return "Ja" if v else "Nein"
        if key == "Wochentag":
            return ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"][v]
        if key == "Platz zum Einpacken":
            return ["eng", "normal", "großzügig"][v-1]
        unit = " %" if key.endswith("(%)") else " s" if key.endswith("(Sek.)") else " m" if key.endswith("(m)") else " Uhr" if key == "Uhrzeit" else ""
        return f"{v}{unit}"
    trials, details, inactive = [row.copy()], [], []
    for key in row.index:
        if key == "Erfahrung" and row["SB-Kasse"]:
            inactive.append("Die Erfahrung der Kassenkraft entfällt an der SB-Kasse.")
            continue
        if key.endswith("(m)") and not row["Neue Kasse öffnet"]:
            inactive.append("Der Weg zur neuen Kasse zählt erst, wenn eine weitere Kasse öffnet.")
            continue
        low, high, step = limits[key]
        old = int(row[key])
        new = old + step if old + step <= high else max(low, old - step)
        trial = row.copy()
        trial[key] = new
        if key == "Neue Kasse öffnet" and not new and row["Weg zur neu öffnenden Kasse (m)"]:
            inactive.append("Für den Einzelvergleich der Kassenöffnung setzen Sie den Weg in der Seitenleiste auf 0 m.")
            continue
        trials.append(trial)
        label = labels.get(key, key.removesuffix(" (%)"))
        details.append((label, f"{describe(key, old)} → {describe(key, new)}",
                        not 3 <= trial["Artikel gesamt"] / trial["Kunden"] <= 20))
    times = model.predict(pd.DataFrame(trials, columns=row.index))
    results = [(label, change, value, value-times[0], outside)
               for (label, change, outside), value in zip(details, times[1:])]
    return times[0], sorted(results, key=lambda x: abs(x[3]), reverse=True), inactive


def show_time_trials(scenario, model, choice, extra, lane_title, fmt):
    st.markdown("#### Was macht die Wartezeit länger oder kürzer?")
    lane = st.radio("Kasse für den Zeitvergleich", list(scenario.index), index=list(scenario.index).index(choice),
                    format_func=lane_title, horizontal=True, key=f"learn_time_{choice}")
    base, results, inactive = time_trials(scenario.loc[lane], model, extra)
    st.write(f"**{lane_title(lane)} · {fmt(base)}** im aktuellen Beispiel. Jede Zeile beginnt wieder bei dieser Zeit und ändert genau eine Angabe.")
    st.caption("Die stärksten Änderungen stehen oben. Grün bedeutet schneller, Orange langsamer. Die Balken zeigen die Größe des Unterschieds.")
    peak = max(1, abs(results[0][3]))
    def seconds(delta):
        return "±0,0 s" if abs(delta) < .05 else f"{delta:+.1f} s".replace(".", ",")
    for label, change, value, delta, outside in results[:6]:
        color = "#176c57" if delta < -.05 else "#ae4818" if delta >= .05 else "#556174"
        width = 100*abs(delta)/peak
        st.markdown(f'<div style="display:grid;grid-template-columns:46% 29% 25%;align-items:center;padding:9px 0;border-bottom:1px solid #dfe5ec">'
                    f'<div><b>{label}</b><br>{change}{" *" if outside else ""}</div>'
                    f'<div style="background:#eff2f7;border-radius:6px;overflow:hidden"><div style="background:{color};height:12px;width:{width:.2f}%"></div></div>'
                    f'<div style="text-align:right"><b style="color:{color}">{seconds(delta)}</b><br>{fmt(value)}</div></div>', unsafe_allow_html=True)
    if any(entry[-1] for entry in results) or not 3 <= scenario.loc[lane,"Artikel gesamt"]/scenario.loc[lane,"Kunden"] <= 20:
        st.caption("Mit * markierte Versuche liegen außerhalb der üblichen 3 bis 20 Artikel pro Person im Training. Solche Schätzungen sind besonders unsicher.")
    with st.expander("Alle Variablen und Zeiten vergleichen"):
        st.dataframe(pd.DataFrame([{"Variable": label, "Von → auf": change + (" *" if outside else ""),
                                   "Neue Wartezeit": fmt(value), "Unterschied (s)": round(delta,1)}
                                  for label, change, value, delta, outside in results]), hide_index=True, use_container_width=True)
        for note in inactive:
            st.caption(note)
    with st.expander("Warum kosten diese Dinge Zeit?"):
        st.markdown("""- **Personen** · Jede weitere Person packt ein und bezahlt. Im Vergleich bleibt die Gesamtzahl der Artikel gleich.
- **Artikel** · Mehr Ware bedeutet meist mehr Scans. Bereits gescannte Ware spart Arbeit.
- **Störungen** · In der Simulation kostet ein einzelnes Scanproblem 12 Sekunden, ein beschädigter Artikel 24 Sekunden und eine Zahlungsstörung 25 Sekunden.
- **Bezahlung** · Eine Barzahlung dauert in der Simulation 9 Sekunden zusätzlich. Ein höherer Baranteil erhöht die Wahrscheinlichkeit solcher Fälle.
- **SB-Kasse** · Eine Altersprüfung dauert im Beispiel 32 statt 18 Sekunden, weil eine Freigabe nötig ist.
- **Uhrzeit und Wochentag** · Sie geben Hinweise auf Stoßzeiten. Bei diesem Vergleich bleibt die Einstellung für Stoßzeit gleich.""")
        st.caption("Diese Zeiten stammen aus der Simulation. Der Wald kennt nur Beispiele und kann deshalb auch unerwartete Richtungen schätzen.")
    st.caption("Die Unterschiede gelten für diese Schlange und die jeweils gezeigte Änderung. Sie lassen sich nicht addieren und sind keine festen Zeitaufschläge.")


def show_factors(row, model, starts, changes, fmt, importance, lane):
    st.markdown("#### Welche Faktoren verschieben diese Prognose?")
    st.write("Im Wald gibt es keine festen Prozentgewichte. Wir verfolgen bei jeder Frage, um wie viele Sekunden sich der Mittelwert ändert. Diese Änderung schreiben wir dem abgefragten Merkmal zu und mitteln über alle Bäume.")
    ranked = changes.loc[changes.abs().sort_values(ascending=False).index]
    base = starts.mean()
    prediction = base + changes.sum()
    st.info(f"**{base:.1f} s** Startwert aller Bäume **{changes.sum():+.1f} s** aus den Entscheidungen ≈ **{fmt(prediction)}**")
    st.caption("Der Startwert ist der Durchschnitt der 100 Baum-Startwerte. Grün verkürzt die Schätzung, Orange verlängert sie.")
    scale = max(ranked.abs().max(), 1)
    for name, delta in ranked.head(6).items():
        width = 48*abs(delta)/scale
        side = "right" if delta < 0 else "left"
        color = "#127264" if delta < 0 else "#b54b1a"
        st.markdown(f'<div style="display:grid;grid-template-columns:42% 36% 22%;align-items:center;font-size:.92rem;margin:6px 0">'
                    f'<span>{name} · <b>{row[name]:g}</b></span><div style="position:relative;background:#eff2f7;height:14px">'
                    f'<div style="position:absolute;left:50%;height:100%;border-left:1px solid #53627d"></div>'
                    f'<div style="position:absolute;{side}:50%;width:{width}%;height:100%;background:{color}"></div></div>'
                    f'<b style="text-align:right;color:{color}">{delta:+.1f} s</b></div>', unsafe_allow_html=True)
    st.caption("Gezeigt sind die sechs größten Beiträge nach Betrag. Die Aufteilung hängt von der Reihenfolge der Fragen ab und belegt keine Ursache.")
    with st.expander("Alle Beiträge für diese Kasse"):
        st.dataframe(pd.DataFrame({"Eingabe": row.reindex(ranked.index), "Beitrag (s)": ranked.round(2)}), use_container_width=True)
    st.markdown("#### Was wäre, wenn …?")
    options = {"Artikel gesamt": (3,160), "Kunden": (1,8), "Barzahlungsanteil (%)": (0,80),
               "Artikel mit Scanproblem (%)": (0,20), "Einpackzeit je Einkauf (Sek.)": (5,45),
               "Bereits gescannte Artikel (%)": (0,60), "Altersprüfung (%)": (0,30)}
    if not row["SB-Kasse"]:
        options["Erfahrung"] = (1,5)
    field = st.selectbox("Einen Faktor ändern", list(options), key=f"learn_field_{lane}")
    original = int(row[field])
    value = st.slider(f"{field} · aktuell {original}", *options[field], original, key=f"learn_trial_{lane}_{field}_{original}")
    trial = row.to_frame().T
    trial[field] = value
    updated = model.predict(trial)[0]
    st.metric("Prognose im Versuch", fmt(updated), f"{updated-prediction:+.1f} Sek.", delta_color="inverse")
    st.caption("Nur dieser Eingabewert ändert sich. Die Kassenszene bleibt erhalten. Der Unterschied zur Ausgangsprognose beantwortet eine andere Frage als der Beitrag zum Startwert oben.")
    if not 3 <= trial["Artikel gesamt"].iloc[0]/trial["Kunden"].iloc[0] <= 20:
        st.warning("Die Simulation enthält nur 3 bis 20 Artikel je Person im Durchschnitt. Diese Kombination liegt außerhalb des Trainingsbereichs.")
    with st.expander("Was zählt über alle Kassen hinweg?"):
        st.write("Wir mischen die Werte eines Merkmals unter den Testfällen fünfmal neu. Je stärker der mittlere absolute Fehler dadurch steigt, desto mehr nutzt das Modell diese Information im Durchschnitt.")
        if st.checkbox("Rangliste berechnen", key="reveal_importance"):
            scores = importance().sort_values(ascending=False)
            st.dataframe(scores.round(2).rename("Zusätzlicher Fehler (Sek.)").to_frame(), use_container_width=True)
            st.caption("Kleine negative Werte sind möglich. Zusammenhängende Merkmale wie Artikel und Personen können einander teilweise ersetzen. Beim Mischen können auch unrealistische Kombinationen entstehen.")


def show_training(data, learning, rule_error, features):
    st.markdown("#### Schaffen Sie es, die Personen-Regel zu schlagen?")
    n = int(learning.iloc[-1,0])
    test_n = int(np.ceil(len(data)*.25))
    total = f"{len(data):,}".replace(",", ".")
    st.write(f"Von {total} simulierten Schlangen mit bekannter Wartezeit dienen **{n} zum Lernen**, **{len(data)-n-test_n} zum Bestimmen der Unsicherheit** und **{test_n} zum Prüfen**.")
    st.write("Die Simulation addiert unter anderem Scan-, Einpack- und Zahlungszeiten sowie zufällige Verzögerungen. Beim Lernen sieht der Wald zu jeder Schlange die Eingaben und die fertige Wartezeit. Die Formel selbst bekommt er nicht.")
    st.caption("Änderungen an der Kasse erzeugen eine neue Prognose. Für neues Lernen braucht es Beispiele mit bekannter Wartezeit und einen neuen Trainingslauf.")
    count = st.select_slider("Trainingsbeispiele", [80, 300, 900, n], value=80, key="learn_samples")
    trees = st.select_slider("Anzahl der Bäume", [1, 5, 25, 100], value=5, key="learn_trees")
    sets = {"Nur Personen": ("Kunden",), "Personen und Artikel": ("Kunden", "Artikel gesamt"), "Alle Faktoren": tuple(features)}
    group = st.radio("Welche Informationen darf der Wald nutzen?", list(sets), horizontal=True, key="learn_features")
    error = experiment(data, count, trees, sets[group])
    full = learning.iloc[-1,1]
    cols = st.columns(3)
    for col, label, score in zip(cols, ["Personen-Regel", "Ihr Versuch", "App-Modell"], [rule_error, error, full]):
        col.metric(label, f"{score:.1f} s")
    st.write("Kleiner ist besser. Liegt die Schätzung einmal 20 Sekunden zu hoch und einmal 40 Sekunden zu niedrig, beträgt der mittlere absolute Fehler 30 Sekunden. Die Personen-Regel ist eine Gerade, die allein aus der Kundenzahl eine Zeit schätzt.")
    if error < rule_error:
        st.success(f"Geschafft! Ihr Wald liegt im Mittel {rule_error-error:.1f} Sekunden näher an den simulierten Zeiten als die Personen-Regel.")
    else:
        st.info("Versuchen Sie zuerst, die Artikelzahl hinzuzunehmen. Halten Sie dabei die Zahl der Bäume und Beispiele gleich.")
    st.write(f"**Kontrollversuch mit 100 Bäumen und allen Faktoren** · Mit 80 Beispielen beträgt der Fehler {learning.iloc[0,1]:.1f} s, mit {n} Beispielen {full:.1f} s.")
    st.caption("Alle Varianten sehen dieselben Prüffälle. Der Versuch ersetzt das App-Modell nicht. Wer Varianten anhand dieser Ergebnisse auswählt, braucht für eine unabhängige Abschlussprüfung weitere unberührte Fälle.")
    st.markdown("**Wie wird das Modell im Markt besser?**")
    st.write("Wartezeiten einheitlich messen, fehlende Stoßzeiten und seltene Störungen gezielt erfassen und nur Informationen verwenden, die beim Anstellen bekannt sind. Danach mit neuen Beispielen trainieren und an späteren Tagen getrennt für Bedien- und SB-Kassen prüfen. Mehr Bäume allein beheben keine Messfehler.")


def render_lab(scenario, choice, model, learning, rule_error, data, importance, fmt, lane_title):
    st.subheader("3 · Vom einzelnen Baum zum Random Forest")
    st.write("Probieren Sie zuerst einen Baum aus. Wechseln Sie dann zu „Viele Bäume“, um die Schätzungen zu verbinden.")
    lane = st.radio("Kasse untersuchen", list(scenario.index), index=list(scenario.index).index(choice),
                    format_func=lane_title, horizontal=True, key=f"learn_lane_{choice}")
    row = scenario.loc[lane]
    paths, starts, ends, changes = explain(model, row)
    st.write(f"**{lane_title(lane)}** · {int(row['Kunden'])} Personen · {int(row['Artikel gesamt'])} Artikel · **{fmt(ends.mean())}** geschätzte Wartezeit")
    sections = ["1 · Ein Baum", "2 · Viele Bäume", "3 · Was zählt?", "4 · Selbst trainieren"]
    section = st.radio("Experiment", sections, horizontal=True, label_visibility="collapsed", key="learn_section")
    if section == sections[0]:
        show_tree(paths, starts, ends, fmt, lane)
    elif section == sections[1]:
        show_forest(ends, fmt)
    elif section == sections[2]:
        show_factors(row, model, starts, changes, fmt, importance, lane)
    else:
        show_training(data, learning, rule_error, list(scenario.columns))
