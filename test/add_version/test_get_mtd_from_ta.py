import json
import logging

import geopandas as gpd
import pytest
from utils import TEST_TILE_EXTENT, _ta_feature, write_ta

from lidar_for_fuel.add_version.export_mtd import export_mtd
from lidar_for_fuel.add_version.get_mtd_from_ta import get_mtd_from_ta


def _get_one_tile(tmp_path, **attributes):
    input_ta = write_ta(tmp_path / "ta.geojson", [_ta_feature(751000.0, 6690000.0, **attributes)])
    (tile,), _ = get_mtd_from_ta(input_ta)
    return tile


def test_get_mtd_from_ta_converts_the_attributes(tmp_path):
    tile = _get_one_tile(tmp_path)

    assert tile == {
        "coordonnees_nw": "0751-6690",
        "systeme_planimetrique": "LAMB93",
        "systeme_altimetrique": "IGN69",
        "code_mission": "22LHDMH",
        "moa_acquisition": "IGN",
        "moe_acquisition": "Eurosense,SFS",
        "moe_classement_automatique": "Avineon",
        "moe_classement_manuel": "NR",
        "date_debut_acquisition": "2024-02-15",
        "date_fin_acquisition": "2024-02-16",
        "date_edition": "2025-10-15",
        "capteur": ["Optech ALTM Galaxy T2000:5060485"],
        "nombre_points": 15511974,
        "procede_classement": "IGN_AUTO_V5",
        "tile_extent": TEST_TILE_EXTENT,
    }
    assert type(tile["nombre_points"]) is int


def test_get_mtd_from_ta_splits_the_sensors(tmp_path):
    tile = _get_one_tile(tmp_path, instrument="RIEGL VQ-780 II-S:H2223888,RIEGL VQ-780 II-S:H2227189")

    assert tile["capteur"] == ["RIEGL VQ-780 II-S:H2223888", "RIEGL VQ-780 II-S:H2227189"]


@pytest.mark.parametrize(
    "classement, reprises, expected",
    [
        ("LHDSTV1", "NR", "ST_AUTO"),
        ("LHDSTV1", "LHDSTV1", "ST_AUTO_MANUEL"),
        ("LHDSTV1", "LHDOV1", "ST_AUTO_MANUEL_POST_EXP"),
        ("LHDSTV1", "LHDOV3", "ST_AUTO_MANUEL_POST_MIXAGE"),
        ("LHDV5", "NR", "IGN_AUTO_V5"),
        ("LHDV5DROM", "NR", "IGN_AUTO_DROM"),
        ("LHDV5", "LHDOV0", "IGN_AUTO_MANUEL"),
        ("LHDV5", "LHDOV1", "IGN_AUTO_POST_EXP"),
        ("LHDV5", "LHDOV2", "IGN_AUTO_POST_CHAMPS"),
        ("LHDV5", "LHDOV3", "IGN_AUTO_POST_MIXAGE"),
        ("LHDV5", "LHDOV4", "IGN_AUTO_POST_CHAMPS_MIXAGE"),
    ],
)
def test_get_mtd_from_ta_deduces_the_classification_process(tmp_path, caplog, classement, reprises, expected):
    tile = _get_one_tile(tmp_path, classement=classement, reprises=reprises)

    assert tile["procede_classement"] == expected
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_get_mtd_from_ta_warns_about_the_unknown_classification_processes(tmp_path, caplog):
    features = [
        _ta_feature(751000.0, 6690000.0, classement="LHDV6"),
        _ta_feature(751000.0, 6689000.0, classement="LHDSTV1", reprises="LHDOV4"),
    ]
    input_ta = write_ta(tmp_path / "ta.geojson", features)

    metadata, _ = get_mtd_from_ta(input_ta)

    assert [tile["procede_classement"] for tile in metadata] == [None, None]
    (warning,) = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert "('LHDV6', 'NR')" in warning
    assert "('LHDSTV1', 'LHDOV4')" in warning


@pytest.mark.parametrize("empty_value", [None, ""])
@pytest.mark.parametrize("other_tile", [True, False])
def test_get_mtd_from_ta_keeps_the_empty_values(tmp_path, other_tile, empty_value):
    empty = {"datedebut": empty_value, "nb_pts": None, "instrument": empty_value, "moeuvreopt": empty_value}
    features = [_ta_feature(751000.0, 6690000.0, **empty)]
    if other_tile:
        features.append(_ta_feature(751000.0, 6689000.0))
    input_ta = write_ta(tmp_path / "ta.geojson", features)

    metadata, _ = get_mtd_from_ta(input_ta)

    names = ["date_debut_acquisition", "nombre_points", "capteur", "moe_classement_manuel"]
    assert [metadata[0][name] for name in names] == [None] * 4
    export_mtd(metadata, tmp_path / "metadata.gpkg")
    written = gpd.read_file(tmp_path / "metadata.gpkg", layer="metadata")
    assert written.loc[0, names].isna().all()
    if other_tile:
        assert written.loc[1, "nombre_points"] == 15511974
        assert written.loc[1, "date_debut_acquisition"] == "2024-02-15"


def test_get_mtd_from_ta_warns_about_the_tiles_without_geometry(tmp_path, caplog):
    features = [_ta_feature(x, 6690000.0) for x in (750000.0, 751000.0, 897000.0)]
    features.insert(1, {**_ta_feature(752000.0, 6690000.0), "geometry": None})
    input_ta = write_ta(tmp_path / "ta.geojson", features)

    metadata, _ = get_mtd_from_ta(input_ta)

    assert [tile["coordonnees_nw"] for tile in metadata] == ["0750-6690", "0751-6690", "0897-6690"]
    (warning,) = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert "1 tiles without geometry" in warning
    assert "0752-6690" in warning


def test_get_mtd_from_ta_without_reference_system(tmp_path):
    input_ta = write_ta(tmp_path / "ta.geojson", [_ta_feature(751000.0, 6690000.0)])
    content = json.loads(input_ta.read_text(encoding="utf-8"))
    del content["crs"]
    input_ta.write_text(json.dumps(content), encoding="utf-8")

    with pytest.raises(ValueError, match="reference system"):
        get_mtd_from_ta(input_ta)


@pytest.mark.parametrize("crs", ["EPSG::999999", "ESRI::54009"])
def test_get_mtd_from_ta_with_an_unknown_reference_system(tmp_path, crs):
    """EPSG:999999 does not exist; ESRI:54009 (Mollweide) exists, but has no EPSG code."""
    input_ta = write_ta(tmp_path / "ta.geojson", [_ta_feature(751000.0, 6690000.0)])
    input_ta.write_text(input_ta.read_text(encoding="utf-8").replace("EPSG::2154", crs), encoding="utf-8")

    with pytest.raises(ValueError, match="reference system"):
        get_mtd_from_ta(input_ta)


def test_get_mtd_from_ta_with_missing_attributes(tmp_path):
    feature = _ta_feature(751000.0, 6690000.0)
    del feature["properties"]["nb_pts"], feature["properties"]["reprises"]
    input_ta = write_ta(tmp_path / "ta.geojson", [feature])

    with pytest.raises(ValueError, match="nb_pts, reprises"):
        get_mtd_from_ta(input_ta)


@pytest.mark.parametrize("features", [[], [{**_ta_feature(751000.0, 6690000.0), "geometry": None}]])
def test_get_mtd_from_ta_without_any_tile(tmp_path, features):
    input_ta = write_ta(tmp_path / "ta.geojson", features)

    with pytest.raises(ValueError, match="No tile"):
        get_mtd_from_ta(input_ta)
