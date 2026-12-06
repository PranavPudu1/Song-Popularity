"""Display names for songs whose text was damaged in the Kaggle file.

About 100 rows lost their accented characters (they appear as "ï¿½") and were cut
short. These maps restore the readable title and artist for display only. Cleaning,
artist grouping and the train/test split always use the original strings, so nothing
here can change a result.
"""
from __future__ import annotations

import re

TRACKS = {
    "I Can See You (Taylorï¿½ï¿½ï¿½s Version) (From The ": "I Can See You (Taylor’s Version) (From The Vault)",
    "Frï¿½ï¿½gil (feat. Grupo Front": "Frágil (feat. Grupo Frontera)",
    "Tï¿½ï¿": "Tá OK",
    "CORAZï¿½ï¿½N VA": "CORAZÓN VACÍO",
    "Novidade na ï¿½ï¿": "Novidade na Área",
    "Donï¿½ï¿½ï¿½t Bl": "Don’t Blame Me",
    "Feliz Cumpleaï¿½ï¿½os Fe": "Feliz Cumpleaños Ferxxo",
    "Novo Balanï¿½": "Novo Balanço",
    "You Belong With Me (Taylorï¿½ï¿½ï¿½s Ve": "You Belong With Me (Taylor’s Version)",
    "Titi Me Preguntï¿": "Tití Me Preguntó",
    "Acrï¿½ï¿½s": "Acróstico",
    "Piï¿½ï¿½man Deï¿": "Pişman Değilim",
    "Niï¿½ï¿½a Bo": "Niña Bonita",
    "Cartï¿½ï¿½o B": "Cartão Black",
    "Conexï¿½ï¿½es de Mï¿½ï¿½fia (feat. Rich ": "Conexões de Máfia (feat. Rich The Kid)",
    "Cupid ï¿½ï¿½ï¿½ Twin Ver. (FIFTY FIFTY) ï¿½ï¿½ï¿½ Spe": "Cupid – Twin Ver. (FIFTY FIFTY) – Sped Up Version",
    "Igualito a Mi Apï¿": "Igualito a Mi Apá",
    "DESPECHï¿": "DESPECHÁ",
    "Arcï¿½ï¿½ngel: Bzrp Music Sessions, Vol": "Arcángel: Bzrp Music Sessions, Vol. 54",
    "Leï¿½": "Leão",
    "Ainï¿½ï¿½ï¿½t Tha": "Ain’t That Some",
    "Thinkinï¿½ï¿½ï¿½ B": "Thinkin’ Bout Me",
    "PLAYA DEL INGLï¿½": "PLAYA DEL INGLÉS",
    "PERO Tï¿": "PERO TÚ",
    "Monotonï¿½": "Monotonía",
    "Sem Alianï¿½ï¿½a no ": "Sem Aliança no Dedo",
    "LA CANCIï¿½": "LA CANCIÓN",
    "Quï¿½ï¿½ Ago": "Qué Agonía",
    "Devil Donï¿½ï¿½ï¿½": "Devil Don’t Know",
    "Muï¿½ï¿½": "Muñecas",
    "Evergreen (You Didnï¿½ï¿½ï¿½t Deserve Me A": "Evergreen (You Didn’t Deserve Me At All)",
    "Agudo Mï¿½ï¿½gi": "Agudo Mágico 3",
    "Tubarï¿½ï¿½o Te": "Tubarão Te Amo",
    "GATï¿½ï¿½": "GATÚBELA",
    "Here We Goï¿½ï¿½ï¿½ Again (feat. Tyler, the Cr": "Here We Go… Again (feat. Tyler, the Creator)",
    "Malvadï¿½ï¿": "Malvadão 3",
    "Donï¿½ï¿½ï¿½t Break My": "Don’t Break My Heart",
    "Volvï¿": "Volví",
    "Lï¿½ï¿½ï¿": "L’enfer",
    "Nostï¿½ï¿½l": "Nostálgico",
    "Vai Lï¿½ï¿½ Em Casa ": "Vai Lá Em Casa Hoje",
    "Cï¿½ï¿½": "Cúrame",
    "Quï¿½ï¿½ Mï¿½ï¿": "Qué Más Pues?",
    "When Iï¿½ï¿½ï¿½m Gone (with Katy ": "When I’m Gone (with Katy Perry)",
    "Esqueï¿½ï¿½a-Me Se For C": "Esqueça-Me Se For Capaz",
    "Miï¿½ï¿½n": "Miénteme",
    "Sï¿½ï¿½": "Súbelo",
    "Cayï¿½ï¿½ La Noche (feat. Cruz Cafunï¿½ï¿½, Abhir Hathi, Bejo, EL IMA)":
        "Cayó La Noche (feat. Cruz Cafuné, Abhir Hathi, Bejo, EL IMA)",
    "Problemï¿½": "Problemón",
    "Seï¿½ï¿½o": "Señorita",
    "Una Noche en Medellï¿½": "Una Noche en Medellín",
    "DANï¿½ï¿½A": "DANÇARINA",
    "Monï¿½ï¿½y so": "Monëy so big",
    "X ï¿½ï¿½LTIMA": "X ÚLTIMA VEZ",
    "Me Arrepentï¿": "Me Arrepentí",
    "RUMBATï¿½": "RUMBATÓN",
    "Despuï¿½ï¿½s de la P": "Después de la Playa",
    "Ensï¿½ï¿½ï¿½ï¿½ame ": "Enséñame a Bailar",
    "El Apagï¿½": "El Apagón",
    "TUS Lï¿½ï¿½GR": "TUS LÁGRIMAS",
    "This Love (Taylorï¿½ï¿½ï¿½s Ve": "This Love (Taylor’s Version)",
    "La Llevo Al Cielo (Ft. ï¿½ï¿½engo F": "La Llevo Al Cielo (Ft. Ñengo Flow)",
    "cï¿½ï¿½mo dormi": "cómo dormiste?",
    "Si Te La Encuentras Por Ahï¿": "Si Te La Encuentras Por Ahí",
    "XQ Te Pones Asï¿": "XQ Te Pones Así",
    "Sin Seï¿½ï": "Sin Señal",
}

ARTISTS = {
    "Arcangel, De La Ghetto, Justin Quiles, Lenny Tavï¿½ï¿½rez, Sech, Dalex, Dimelo Flow, Rich Music":
        "Arcangel, De La Ghetto, Justin Quiles, Lenny Tavárez, Sech, Dalex, Dimelo Flow, Rich Music",
    "Bad Bunny, The Marï¿½ï": "Bad Bunny, The Marías",
    "Beyoncï¿": "Beyoncé",
    "Bomba Estï¿½ï¿½reo, Bad B": "Bomba Estéreo, Bad Bunny",
    "Dj LK da Escï¿½ï¿½cia, Tchakabum, mc jhenny, M": "Dj LK da Escócia, Tchakabum, mc jhenny…",
    "Eden Muï¿½ï": "Eden Muñoz",
    "Elley Duhï¿": "Elley Duhé",
    "Jasiel Nuï¿½ï¿½ez, Peso P": "Jasiel Nuñez, Peso Pluma",
    "Jordan Fisher, Josh Levi, Finneas O'Connell, 4*TOWN (From Disney and Pixarï¿½ï¿½ï¿½s Turning Red), Topher Ngo, Grayson Vill":
        "Jordan Fisher, Josh Levi, Finneas O’Connell, 4*TOWN (From Disney and Pixar’s Turning Red), Topher Ngo, Grayson Villanueva",
    "Josï¿½ï¿½ Felic": "José Feliciano",
    "Junior H, Eden Muï¿½ï": "Junior H, Eden Muñoz",
    "Justin Quiles, Lenny Tavï¿½ï¿½rez, BL": "Justin Quiles, Lenny Tavárez, BLESSD",
    "Kendrick Lamar, Beyoncï¿": "Kendrick Lamar, Beyoncé",
    "Luciano, Aitch, Bï¿½": "Luciano, Aitch, BIA",
    "Luï¿½ï¿½sa Sonza, MC Frog, Dj Gabriel do Borel, Davi K": "Luísa Sonza, MC Frog, Dj Gabriel do Borel, Davi Kneip",
    "Marï¿½ï¿½lia Mendo": "Marília Mendonça",
    "Marï¿½ï¿½lia Mendonï¿½ï¿½a, George Henrique &": "Marília Mendonça, George Henrique & Rodrigo",
    "Marï¿½ï¿½lia Mendonï¿½ï¿½a, Hugo & G": "Marília Mendonça, Hugo & Guilherme",
    "Marï¿½ï¿½lia Mendonï¿½ï¿½a, Maiara &": "Marília Mendonça, Maiara & Maraisa",
    "Matuï¿½ï¿½, Wiu, ": "Matuê, Wiu, Teto",
    "Michael Bublï¿": "Michael Bublé",
    "Mï¿½ï¿½ne": "Måneskin",
    "Quevedo, La Pantera, Juseph, Cruz Cafunï¿½ï¿½, Bï¿½ï¿½jo, Abhir Hathi":
        "Quevedo, La Pantera, Juseph, Cruz Cafuné, Béjo, Abhir Hathi",
    "ROSALï¿½": "ROSALÍA",
    "Rauw Alejandro, ROSALï¿½": "Rauw Alejandro, ROSALÍA",
    "Rich The Kid, Matuï¿": "Rich The Kid, Matuê",
    "Rï¿½ï": "Rema",
    "Rï¿½ï¿½ma, Selena G": "Rema, Selena Gomez",
    "Schï¿½ï¿½rze, DJ R": "Schürze, DJ Robin",
    "Sebastian Yatra, Manuel Turizo, Beï¿½ï": "Sebastian Yatra, Manuel Turizo, Beéle",
    "Semicenk, Doï¿½ï¿½u ": "Semicenk, Doğu Swag",
    "The Weeknd, ROSALï¿½": "The Weeknd, ROSALÍA",
    "Tiï¿½ï¿": "Tiësto",
    "Tiï¿½ï¿½sto, Ava": "Tiësto, Ava Max",
    "Tiï¿½ï¿½sto, Kar": "Tiësto, Karol G",
    "Tiï¿½ï¿½sto, Tate M": "Tiësto, Tate McRae",
    "Wisin & Yandel, ROSALï¿½": "Wisin & Yandel, ROSALÍA",
    "Xamï¿½ï¿½, Gustah, Neo B": "Xamã, Gustah, Neo Beats",
    "Zï¿½ï¿½ Fe": "Zé Felipe",
    "Zï¿½ï¿½ Neto & Crist": "Zé Neto & Cristiano",
}

_DAMAGE = re.compile(r"(?:ï¿½|ï¿|ï)+")


def _fallback(s: str) -> str:
    return re.sub(r"\s+", " ", _DAMAGE.sub("", s)).strip()


def display_track(raw: str) -> str:
    raw = str(raw)
    return TRACKS.get(raw) or (_fallback(raw) if "ï" in raw else raw.strip())


def display_artists(raw: str) -> str:
    raw = str(raw)
    return ARTISTS.get(raw) or (_fallback(raw) if "ï" in raw else raw.strip())


def _token_map() -> dict:
    """Lower-cased damaged artist token -> readable name, built from the full-string map above."""
    out = {}
    for raw, shown in ARTISTS.items():
        a = [t.strip() for t in re.split(r",|&", raw) if t.strip()]
        b = [t.strip() for t in re.split(r",|&", shown) if t.strip()]
        if len(a) == len(b):
            for x, y in zip(a, b):
                out[x.lower()] = y.rstrip("…")
    return out


_TOKENS = _token_map()


def display_group(group: str, raw_artists: str) -> str:
    """Readable name for an artist group (groups are stored lower-cased)."""
    if group in _TOKENS:
        return _TOKENS[group]
    for token in re.split(r",|&", str(raw_artists)):
        if token.strip().lower() == group:
            return _fallback(token) if "ï" in token else token.strip()
    return group
