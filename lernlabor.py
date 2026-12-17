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


def show_tree(paths, starts, ends, fmt, lane):
    st.markdown("#### Spielen Sie einen Entscheidungsbaum")
    st.write("Ein Baum sortiert frühere Einkäufe mit Ja-Nein-Fragen. Beim Training probiert er verschiedene Grenzwerte. Er wählt die Aufteilung, bei der die Wartezeiten innerhalb der beiden Gruppen möglichst wenig um ihren jeweiligen Mittelwert streuen.")
    i = st.slider("Welchen Baum möchten Sie ausprobieren?", 1, len(paths), 1, key="learn_tree") - 1
    steps = paths[i]
    n = st.slider("Frage auf dem Weg zur Prognose", 1, len(steps), 1, key=f"learn_step_{lane}_{i}") - 1
    name, value, limit, left, before, after, cases, branches = steps[n]
    st.progress((n + 1) / len(steps), text=f"Frage {n+1} von {len(steps)} · bisherige Schätzung {fmt(before)}")
    st.info(f"**{name} ≤ {limit:g}?**  \nDer Wert Ihrer Schlange liegt bei **{value:g}**.")
    st.caption("Bei Ja-Nein-Merkmalen bedeutet 1 Ja und 0 Nein. Die Wochentage zählen ab Montag mit 0.")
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
    with st.expander("Den gesamten Entscheidungsweg aufdecken"):
        st.dataframe(pd.DataFrame([{
            "Frage": f"{f} ≤ {t:g}?", "Wert": f"{v:g}", "Antwort": "Ja" if l else "Nein",
            "Beispiele": k, "Änderung (s)": round(b-a, 1), "Schätzung": fmt(b)
        } for f, v, t, l, a, b, k, _ in steps]), hide_index=True, use_container_width=True)
        st.write(f"Baum {i+1} startet bei **{fmt(starts[i])}**. Am Ende des Weges, im sogenannten Blatt, ergibt der Durchschnitt der {steps[-1][6]} dort gelandeten Trainingsbeispiele **{fmt(ends[i])}**.")


def show_forest(ends, fmt):
    st.markdown("#### Wie wird aus vielen Bäumen eine Zeit?")
    st.write("Jeder Baum zieht zufällig Trainingsbeispiele mit Zurücklegen. Einige Beispiele kommen mehrfach vor, andere fehlen. Dadurch lernen die Bäume unterschiedliche Fragen. Jeder Baum liefert eine Zeit und zählt beim Mitteln gleich viel.")
    k = st.select_slider("Wie viele Bäume dürfen mitrechnen?", [1, 2, 3, 5, 10, 25, 50, 100], value=3, key="learn_votes")
    votes = ends[:k]
    one, two, three = st.columns(3)
    one.metric("Baum 1", fmt(ends[0]))
    two.metric(f"Mittel aus {k}", fmt(votes.mean()))
    three.metric("App · alle 100", fmt(ends.mean()))
    if k <= 5:
        st.write(f"({' + '.join(f'{v:.1f}' for v in votes)}) ÷ {k} ≈ **{votes.mean():.1f} Sekunden**")
    else:
        st.write(f"{votes.sum():.1f} Sekunden ÷ {k} ≈ **{votes.mean():.1f} Sekunden**")
    if k > 1:
        history = pd.DataFrame({
            "Einzelner Baum": votes,
            "Bisheriger Mittelwert": np.cumsum(votes)/np.arange(1, k+1),
        }, index=pd.RangeIndex(1, k+1, name="Baum"))
        st.line_chart(history, height=225)
    else:
        st.info("Mit einem Baum entscheidet eine einzige Schätzung. Ziehen Sie den Regler nach rechts und beobachten Sie den Mittelwert.")
    st.caption("Mehr Bäume können einzelne Ausreißer ausgleichen. Auch ein stabiler Mittelwert kann danebenliegen. Wie gut er ist, zeigen erst unbekannte Fälle.")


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
    st.subheader("4 · Wie kommt der Random Forest auf diese Zeit?")
    lane = st.radio("Kasse untersuchen", list(scenario.index), index=list(scenario.index).index(choice),
                    format_func=lane_title, horizontal=True, key=f"learn_lane_{choice}")
    row = scenario.loc[lane]
    paths, starts, ends, changes = explain(model, row)
    st.write(f"**{lane_title(lane)}** · {int(row['Kunden'])} Personen · {int(row['Artikel gesamt'])} Artikel · **{fmt(ends.mean())}** geschätzte Wartezeit")
    sections = ["1 · Baum spielen", "2 · Wald bilden", "3 · Faktoren testen", "4 · Modell trainieren"]
    section = st.radio("Experiment", sections, horizontal=True, label_visibility="collapsed", key="learn_section")
    if section == sections[0]:
        show_tree(paths, starts, ends, fmt, lane)
    elif section == sections[1]:
        show_forest(ends, fmt)
    elif section == sections[2]:
        show_factors(row, model, starts, changes, fmt, importance, lane)
    else:
        show_training(data, learning, rule_error, list(scenario.columns))
