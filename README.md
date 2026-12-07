# Welche Kasse ist schneller?

Interaktives Streamlit-Dashboard für den Workshop „Wenn Prozesse denken lernen“. Das Beispiel führt vom Bauchgefühl über Einflussgrößen und eine Modellprognose bis zur Übertragung auf Unternehmensprozesse. Alle Daten sind simuliert.

## Starten

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Im Workshop zuerst eine Kasse anhand der Schlangenlänge und optional der Wagenfüllung wählen. Die Live-Anzeigen der Kassen A bis C liegen auf der Illustration `Bild.png`. Kasse D steht darunter. Anschließend die Prognose aufdecken. In der Seitenleiste lassen sich Eingaben zu Einkauf, Zahlung, Einpacken und Kassenablauf pro Schlange ändern. Anteile für künftige Ereignisse wie Barzahlungen oder Scanprobleme sind Schätzwerte.

Beim ersten Aufdecken der Prognose trainiert die App zwei Modelle mit unterschiedlichen Mengen simulierter Beispiele („1 Tag“ und „1 Jahr“). Beide Modelle laufen auf denselben zurückgehaltenen Testfällen. Die App verwendet das mit mehr Beispielen trainierte Modell für die Prognose. Per Klick lässt sich seine Merkmalswichtigkeit auf den Testfällen berechnen.

## Streamlit Community Cloud

Nach dem Hochladen auf GitHub beim Anlegen der App das Repository und den gewünschten Branch auswählen und als Hauptdatei `app.py` angeben. Die Cloud installiert die Abhängigkeiten aus `requirements.txt`. Es werden keine Zugangsdaten oder externen Datenquellen benötigt.
