"""
Get the metadata of the LiDAR tiles from a tile index ("tableau d'assemblage", TA) in GeoJSON.

Unlike the WFS service of the IGN Géoplateforme, which only holds the released tiles, the TA of a
block also holds the production tiles of its buffer (500 m).
"""

import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd

logger = logging.getLogger(__name__)

# TA attribute -> name of the written attribute
TEXT_ATTRIBUTES = {
    "nom": "coordonnees_nw",
    "rig": "systeme_planimetrique",
    "rea": "systeme_altimetrique",
    "codemissio": "code_mission",
    "mouvrage": "moa_acquisition",
    "moeuvreacq": "moe_acquisition",
    "moeuvrecla": "moe_classement_automatique",
    "moeuvreopt": "moe_classement_manuel",
}
DATE_ATTRIBUTES = {
    "datedebut": "date_debut_acquisition",
    "datefin": "date_fin_acquisition",
    "dateeditio": "date_edition",
}
SENSOR_ATTRIBUTE = "instrument"
POINT_COUNT_ATTRIBUTE = "nb_pts"
CLASSIFICATION_ATTRIBUTES = ("classement", "reprises")

REQUIRED_ATTRIBUTES = (
    *TEXT_ATTRIBUTES,
    *DATE_ATTRIBUTES,
    SENSOR_ATTRIBUTE,
    POINT_COUNT_ATTRIBUTE,
    *CLASSIFICATION_ATTRIBUTES,
)

# (classement, reprises) -> procede_classement
CLASSIFICATION_PROCESSES = {
    ("LHDSTV1", "NR"): "ST_AUTO",
    ("LHDSTV1", "LHDSTV1"): "ST_AUTO_MANUEL",
    ("LHDSTV1", "LHDOV1"): "ST_AUTO_MANUEL_POST_EXP",
    ("LHDSTV1", "LHDOV3"): "ST_AUTO_MANUEL_POST_MIXAGE",
    ("LHDV5", "NR"): "IGN_AUTO_V5",
    ("LHDV5DROM", "NR"): "IGN_AUTO_DROM",
    ("LHDV5", "LHDOV0"): "IGN_AUTO_MANUEL",
    ("LHDV5", "LHDOV1"): "IGN_AUTO_POST_EXP",
    ("LHDV5", "LHDOV2"): "IGN_AUTO_POST_CHAMPS",
    ("LHDV5", "LHDOV3"): "IGN_AUTO_POST_MIXAGE",
    ("LHDV5", "LHDOV4"): "IGN_AUTO_POST_CHAMPS_MIXAGE",
}


def _parse_tile(tile: dict) -> dict:
    """Convert the TA attributes of a tile into the names and values to write.

    Args:
        tile (dict): Attributes of the tile in the TA.

    Returns:
        dict: Metadata of the tile. The empty TA values are None.
    """
    # An empty value is None, NaN, NaT or an empty string, depending on the type of the TA column.
    tile = {name: None if pd.isna(tile[name]) or tile[name] == "" else tile[name] for name in REQUIRED_ATTRIBUTES}

    metadata = {
        new_name: None if tile[name] is None else str(tile[name]) for name, new_name in TEXT_ATTRIBUTES.items()
    }
    for name, new_name in DATE_ATTRIBUTES.items():
        metadata[new_name] = None if tile[name] is None else pd.Timestamp(tile[name]).strftime("%Y-%m-%d")

    sensors = tile[SENSOR_ATTRIBUTE]
    metadata["capteur"] = None if sensors is None else sensors.split(",")
    point_count = tile[POINT_COUNT_ATTRIBUTE]
    metadata["nombre_points"] = None if point_count is None else int(point_count)
    metadata["procede_classement"] = CLASSIFICATION_PROCESSES.get(
        tuple(tile[name] for name in CLASSIFICATION_ATTRIBUTES)
    )
    return metadata


def get_mtd_from_ta(input_ta: Path) -> tuple[list[dict], int]:
    """Get the metadata of every tile of a TA, in the reference system of the TA.

    Args:
        input_ta (Path): Path to the TA (GeoJSON), one feature per tile.

    Returns:
        tuple[list[dict], int]: One dictionary per tile, with its extent as (minx, maxx, miny, maxy)
            under the ``tile_extent`` key, and the EPSG code of the TA. The tiles without geometry
            are ignored, with a warning.

    Raises:
        ValueError: If attributes are missing in the TA, if its reference system is missing or
            unknown, or if it holds no tile.
    """
    ta = gpd.read_file(input_ta)
    if ta.empty:
        raise ValueError(f"No tile in the TA {input_ta}")

    missing_attributes = [name for name in REQUIRED_ATTRIBUTES if name not in ta.columns]
    if missing_attributes:
        raise ValueError(f"Missing attributes in the TA {input_ta}: {', '.join(missing_attributes)}")

    # A GeoJSON without "crs" is read in EPSG:4326, whatever its coordinates.
    epsg = ta.crs.to_epsg() if ta.crs else None
    if epsg is None or (ta.crs.is_geographic and abs(ta.total_bounds).max() > 180):
        raise ValueError(f"Missing or unknown reference system (crs) in the TA {input_ta}")

    bounds = ta.bounds.dropna()
    if len(bounds) < len(ta):
        ignored_tiles = ta.loc[~ta.index.isin(bounds.index), "nom"].tolist()
        logger.warning(
            "%d tiles without geometry are ignored in the TA %s: %s", len(ignored_tiles), input_ta, ignored_tiles
        )

    metadata = []
    unknown_processes = set()
    for index, minx, miny, maxx, maxy in bounds.itertuples():
        tile = ta.loc[index].to_dict()
        tile_metadata = _parse_tile(tile)
        if tile_metadata["procede_classement"] is None:
            unknown_processes.add(tuple(str(tile[name]) for name in CLASSIFICATION_ATTRIBUTES))
        metadata.append({**tile_metadata, "tile_extent": (minx, maxx, miny, maxy)})

    if not metadata:
        raise ValueError(f"No tile with a geometry in the TA {input_ta}")
    if unknown_processes:
        logger.warning(
            "Unknown (classement, reprises) in the TA %s, 'procede_classement' is left empty: %s",
            input_ta,
            sorted(unknown_processes),
        )

    logger.info("Found %d tiles in the TA %s", len(metadata), input_ta)
    return metadata, epsg
