# Welche Kasse ist schneller?

Interaktives Streamlit-Dashboard für den Workshop „Wenn Prozesse denken lernen“. Das Beispiel führt vom Bauchgefühl über Einflussgrößen und eine Modellprognose bis zur Übertragung auf Unternehmensprozesse. Alle Daten sind simuliert.

## Starten

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Im Workshop zuerst eine Kasse wählen und anschließend die Prognose aufdecken. In der Seitenleiste lassen sich die Warteschlangen verändern. Das Modell wird beim ersten Aufruf auf simulierten Daten trainiert; Testfehler und Merkmalswichtigkeit werden auf zurückgehaltenen Daten berechnet. Die Demo setzt voraus, dass auch zukünftige Störungen und Zahlarten bekannt sind; das ist in der Praxis nicht allgemein der Fall.

## Streamlit Community Cloud

Nach dem Hochladen auf GitHub beim Anlegen der App das Repository und den gewünschten Branch auswählen und als Hauptdatei `app.py` angeben. Die Cloud installiert die Abhängigkeiten aus `requirements.txt`. Es werden keine Zugangsdaten oder externen Datenquellen benötigt.
