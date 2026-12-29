import json
from pathlib import Path

DATA_DIR = Path("data/pointcloud")
TEST_TILE = "test_semis_2024_0751_6690_LA93_IGN69.laz"
# Extent of TEST_TILE, i.e. the LiDAR HD tile whose north-west corner is (751000, 6690000).
TEST_TILE_EXTENT = (751000.0, 752000.0, 6689000.0, 6690000.0)


class FakeResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return self._payload


def _tile_feature(nw_x: float, nw_y: float, code_mission: str = "22LHDMH") -> dict:
    """Build a WFS feature mimicking a 1 km x 1 km LiDAR HD metadata tile."""
    metadata = {
        "capteur": ["Optech ALTM Galaxy T2000:5060485"],
        "code_mission": code_mission,
        "date_edition": "2025-10-15",
        "coordonnees_NW": f"{int(nw_x // 1000):04d}-{int(nw_y // 1000):04d}",
        "procede_classement": "IGN_AUTO_V5",
        "date_debut_acquisition": "2024-02-15",
    }
    return {
        "type": "Feature",
        "properties": {
            "capteur": '{"Optech ALTM Galaxy T2000:5060485"}',
            "code_mission": code_mission,
            "date_edition": "2025-10-15Z",
            "url_npl": "https://data.geopf.fr/telechargement/whatever.copc.laz",
            "metadata": json.dumps(metadata),
        },
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                [
                    [nw_x, nw_y - 1000],
                    [nw_x + 1000, nw_y - 1000],
                    [nw_x + 1000, nw_y],
                    [nw_x, nw_y],
                    [nw_x, nw_y - 1000],
                ]
            ],
        },
    }


def _ta_feature(nw_x: float, nw_y: float, **attributes) -> dict:
    """Build a feature mimicking a 1 km x 1 km tile of a TA; ``attributes`` override the default ones."""
    properties = {
        "territoire": "France métropolitaine (hors Corse)",
        "rig": "LAMB93",
        "rea": "IGN69",
        "srid": 2154,
        "mouvrage": "IGN",
        "moeuvrecla": "Avineon",
        "moeuvreopt": "NR",
        "classement": "LHDV5",
        "path_sauv": "NR",
        "dateeditio": "2025-10-15",
        "nom": f"{int(nw_x // 1000):04d}-{int(nw_y // 1000):04d}",
        "reprises": "NR",
        "diffusion": False,
        "datedebut": "2024-02-15",
        "datefin": "2024-02-16",
        "instrument": "Optech ALTM Galaxy T2000:5060485",
        "nb_pts": 15511974,
        "moeuvreacq": "Eurosense,SFS",
        "fichier": "Semis_2024",
        "codemissio": "22LHDMH",
        **attributes,
    }
    geometry = _tile_feature(nw_x, nw_y)["geometry"]
    return {"type": "Feature", "properties": properties, "geometry": geometry}


def write_ta(path: Path, features: list[dict], epsg: int = 2154) -> Path:
    """Write a TA in GeoJSON, in Lambert 93 by default."""
    crs = {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{epsg}"}}
    path.write_text(json.dumps({"type": "FeatureCollection", "crs": crs, "features": features}), encoding="utf-8")
    return path
