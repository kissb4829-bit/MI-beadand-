# Labdarúgó kezdőcsapat kombinatorikus optimalizálása Genetikus Algoritmussal

- **Szerző:** Kiss Balázs (Neptun-kód: `GH044N`)
- **Intézmény:** Miskolci Egyetem, Gazdaságtudományi Kar – Gazdasági adatelemzés szak
- **Tárgy:** Mesterséges intelligencia alapjai

## A projekt leírása
A projekt egy többválasztásos, költségvetési korlátos hátizsák-problémát old meg sportanalitikai környezetben. A program külső evolúciós könyvtárak használata nélkül, tiszta Python nyelven valósítja meg a genetikus algoritmus összes elemét (versenyszelekció, pozícióőrző blokk-keresztezés, génmutáció, elitizmus és nemlineáris büntetőfüggvény).

## Fájlstruktúra
- `football_ga.py` – A genetikus algoritmus és a paraméterérzékenységi kísérletek teljes forráskódja.
- `dokumentacio.pdf` – A lefordított, 4 oldalas A4-es IEEE konferencia formátumú dokumentáció.
- `dokumentacio.docx` – A kétoszlopos IEEE formátumú Word dokumentáció.
- `main.tex` – A dokumentáció LaTeX forráskódja.
- `fig1_convergence.png`, `fig2_diversity.png`, `fig3_players.png` – A futtatási eredményeket szemléltető ábrák.

## Futtatás
```bash
pip install numpy matplotlib
python football_ga.py
```
