"""Dark-mode defense-grade Streamlit Ground Control Station (GCS) for UAV Wildfire Vision."""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import pydeck as pdk
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import load_mission_config, resolve_project_path  # noqa: E402
from src.mapping.georeferencing import GeoReferencer, UAVTelemetry  # noqa: E402
from src.pipeline.mission_engine import MissionEngine  # noqa: E402

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ESRI_SATELLITE_TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"

st.set_page_config(
    page_title="İHA Orman Yangını Yer Kontrol İstasyonu (GCS)",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

TACTICAL_CSS = """
<style>
    .stApp {
        background-color: #090d12;
        color: #e6edf3;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d131b 0%, #101822 100%);
        border-right: 1px solid #1d2c3d;
    }
    .gcs-header {
        background: linear-gradient(95deg, #0d1824 0%, #132536 55%, #0e1720 100%);
        border: 1px solid #1f3d58;
        border-left: 4px solid #00d4ff;
        padding: 15px 22px;
        border-radius: 8px;
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
    }
    .gcs-title {
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 1.42rem;
        font-weight: 700;
        color: #00d8ff;
        letter-spacing: 0.9px;
        margin: 0;
    }
    .gcs-subtitle {
        font-size: 0.84rem;
        color: #9cb2c9;
        margin-top: 4px;
    }
    .gcs-badge {
        font-family: 'Consolas', monospace;
        font-size: 0.76rem;
        font-weight: 700;
        padding: 6px 12px;
        border-radius: 999px;
        background-color: rgba(0, 216, 255, 0.12);
        border: 1px solid rgba(0, 216, 255, 0.45);
        color: #7ce8ff;
        white-space: nowrap;
    }
    .kpi-card {
        background: linear-gradient(180deg, #121b26 0%, #0e151e 100%);
        border: 1px solid #203142;
        border-top: 3px solid #00c6ff;
        border-radius: 8px;
        padding: 12px 14px;
        min-height: 96px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.28);
    }
    .kpi-card.danger {
        border-top-color: #ff3b3b;
        background: linear-gradient(180deg, #231419 0%, #160e11 100%);
    }
    .kpi-card.warn {
        border-top-color: #ff9f1c;
        background: linear-gradient(180deg, #221b12 0%, #16120c 100%);
    }
    .kpi-card.safe {
        border-top-color: #26d07c;
        background: linear-gradient(180deg, #102019 0%, #0d1713 100%);
    }
    .kpi-card.water {
        border-top-color: #38a8ff;
        background: linear-gradient(180deg, #101e2c 0%, #0c1620 100%);
    }
    .kpi-card.oblique {
        border-top-color: #6c8ead;
        background: linear-gradient(180deg, #131a22 0%, #0e141b 100%);
    }
    .kpi-label {
        font-size: 0.71rem;
        text-transform: uppercase;
        letter-spacing: 0.85px;
        color: #8fa6be;
        margin-bottom: 5px;
    }
    .kpi-value {
        font-family: 'Consolas', monospace;
        font-size: 1.22rem;
        font-weight: 700;
        color: #f2f7fc;
    }
    .kpi-sub {
        font-size: 0.77rem;
        color: #a0b6cc;
        margin-top: 4px;
    }
    .panel-bar {
        background-color: #111923;
        border: 1px solid #1f3042;
        border-left: 3px solid #00c8ff;
        padding: 7px 12px;
        border-radius: 6px;
        margin-bottom: 8px;
        font-family: 'Consolas', monospace;
        font-size: 0.90rem;
        font-weight: 600;
        color: #d9e8f5;
    }
    .alert-box {
        font-family: 'Consolas', monospace;
        font-size: 0.84rem;
        padding: 8px 12px;
        border-radius: 5px;
        margin-bottom: 6px;
        border-left: 4px solid #00c2ff;
        background-color: #111a24;
    }
    .alert-box.crit {
        border-left-color: #ff3b3b;
        background-color: #281317;
        color: #ffa3a3;
    }
    .alert-box.warn {
        border-left-color: #ffb020;
        background-color: #251d11;
        color: #ffd88a;
    }
</style>
"""
st.markdown(TACTICAL_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Yapay zeka modelleri GPU belleğine yükleniyor...")
def get_mission_engine() -> MissionEngine:
    """Load and cache MissionEngine once across Streamlit reruns."""
    cfg = load_mission_config()
    return MissionEngine(config=cfg)


def _encode_jpeg_bytes(frame_bgr: Any, quality: int = 84) -> bytes:
    """Fast OpenCV JPEG encoding (~1.5 ms, ~45 KB) for smooth WebSocket streaming in Streamlit."""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else b""


def list_test_videos(video_dir: Path) -> list[Path]:
    """Return available video files inside test_videos/."""
    if not video_dir.exists():
        return []
    return sorted(p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def render_kpi_strip(container: Any, tel: dict[str, Any] | None, detect_smoke: bool = False) -> None:
    """Render top 5 tactical KPI status cards."""
    if tel is None:
        smoke_lbl = "Duman: %0.00" if detect_smoke else "Yanmış: %0.00"
        fire_val, fire_sub, fire_cls = "BEKLEMEDE", f"Ateş: %0.00 | {smoke_lbl}", ""
        spread_val, spread_sub, spread_cls = "BEKLEMEDE", "Riskli Bölge: -", ""
        hlz_val, hlz_sub, hlz_cls = "BEKLEMEDE", "Sadece Dikey Görüntüde Aktif", ""
        water_val, water_sub, water_cls = "0 KAYNAK", "Su Alanı: %0.00", ""
        mode_val, mode_sub, mode_cls = "HAZIR", "Canlı/Araç: 0 | FPS: -", "safe"
    else:
        vm = tel.get("view_mode", {})
        is_nadir = bool(vm.get("is_nadir", True))
        sp = tel.get("spread_risk", {})

        fire_active = tel["fire_active"]
        fire_val = "YANGIN AKTİF" if fire_active else "SAHA TEMİZ"
        if detect_smoke:
            sec_lbl = f"Duman: %{tel['smoke_area_pct']:.2f}"
        elif is_nadir:
            sec_lbl = f"Yanmış: %{tel.get('burned_area_pct', 0.0):.2f}"
        else:
            sec_lbl = "Eğik Açı"
        fire_sub = f"Ateş: %{tel['fire_area_pct']:.2f} | {sec_lbl}"
        fire_cls = "danger" if fire_active else "safe"

        if not is_nadir:
            spread_val = "PASİF (EĞİK)"
            spread_sub = "Dikey İHA görüntüsü bekleniyor"
            spread_cls = "oblique"
        elif sp.get("active"):
            az = sp.get("azimuth_deg")
            az_s = f" ({az:.0f}°)" if az is not None else ""
            spread_val = f"{sp['compass']} · {sp['compass_full_tr']}{az_s}"
            rk_m2 = sp.get("risk_area_m2")
            rk_s = f"{rk_m2:.0f} m²" if rk_m2 is not None else f"%{sp.get('risk_area_pct', 0.0):.1f}"
            spread_sub = f"İleri Riskli Bölge: {rk_s}"
            spread_cls = "warn"
        else:
            spread_val = "BELİRSİZ / YOK"
            spread_sub = "Riskli Bölge: 0 m²"
            spread_cls = ""

        hlz = tel["hlz"]
        if not is_nadir:
            hlz_val = "PASİF (EĞİK)"
            hlz_sub = "Yalnızca dikey açı modunda aktif"
            hlz_cls = "oblique"
        else:
            hlz_status = hlz["risk_status"]
            hlz_val = "GÜVENLİ BÖLGE" if hlz_status == "GUVENLI" else hlz_status
            rad_txt = f"{hlz['radius_m']:.1f} m" if hlz["radius_m"] is not None else f"{hlz['radius_px']:.0f} px"
            dist_fire_txt = (
                f"Yangına: {hlz['distance_to_fire_m']:.0f} m"
                if hlz.get("distance_to_fire_m") is not None
                else "Temiz Saha"
            )
            hlz_sub = f"Yarıçap: {rad_txt} | {dist_fire_txt}"
            hlz_cls = (
                "danger"
                if hlz_status == "TEHLIKELI"
                else ("warn" if hlz_status == "SINIRDA" or not hlz["found"] else "safe")
            )

        ws_list = tel.get("water_sources", [])
        water_pct = tel.get("water_area_pct", 0.0)
        if ws_list:
            water_val = f"{len(ws_list)} SU KAYNAĞI"
            top_ws = ws_list[0]
            dist_txt = (
                f"Yangına: {top_ws['distance_to_fire_m']:.0f} m"
                if top_ws.get("distance_to_fire_m") is not None
                else "İkmal Hazır"
            )
            area_txt = f"{top_ws['area_m2']:.0f} m²" if top_ws.get("area_m2") is not None else f"%{water_pct:.1f}"
            water_sub = f"{area_txt} | {dist_txt}"
            water_cls = "water"
        else:
            water_val = "TESPİT YOK"
            water_sub = f"Su Alanı: %{water_pct:.2f}"
            water_cls = ""

        lc = tel["living_counts"]
        mode_tag = "DİKEY İHA" if is_nadir else "EĞİK AÇI"
        mode_val = f"{mode_tag} · {tel['fps']:.1f} FPS"
        mode_sub = f"Canlı/Araç: {lc['total']} (Riskte: {lc['in_danger']})"
        mode_cls = "danger" if lc["in_danger"] > 0 else ("safe" if is_nadir else "oblique")

    with container.container():
        c1, c2, c3, c4, c5 = st.columns(5)
        cards = [
            (c1, "YANGIN & YANMIŞ ALAN", fire_val, fire_sub, fire_cls),
            (c2, "YAYILIM & RİSKLİ BÖLGE", spread_val, spread_sub, spread_cls),
            (c3, "GÜVENLİ BÖLGE (HLZ)", hlz_val, hlz_sub, hlz_cls),
            (c4, "SU KAYNAĞI & İKMAL", water_val, water_sub, water_cls),
            (c5, "KAMERA MODU & CANLI", mode_val, mode_sub, mode_cls),
        ]
        for col, title, val, sub, cls_name in cards:
            col.markdown(
                f"""
                <div class="kpi-card {cls_name}">
                    <div class="kpi-label">{title}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def build_gps_table(tel: dict[str, Any] | None) -> pd.DataFrame:
    """Build a structured tactical GPS coordinates table from frame telemetry."""
    rows: list[dict[str, Any]] = []
    if tel is None:
        return pd.DataFrame(columns=["Nokta Türü", "Durum", "Enlem (Lat)", "Boylam (Lon)", "Detay"])

    uav = tel["uav_telemetry"]
    vm = tel.get("view_mode", {})
    is_nadir = bool(vm.get("is_nadir", True))
    rows.append(
        {
            "Nokta Türü": "İHA Platformu",
            "Durum": "DİKEY MOD" if is_nadir else "EĞİK MOD",
            "Enlem (Lat)": f"{uav['lat']:.6f}",
            "Boylam (Lon)": f"{uav['lon']:.6f}",
            "Detay": f"İrtifa: {uav['alt_m']:.0f} m | Pitch: {uav['pitch_deg']:.0f}° | GSD: {tel['gsd_m_per_px']*100:.1f} cm/px",
        }
    )

    if tel["fire_centroid_gps"] is not None:
        sp = tel.get("spread_risk", {})
        sp_det = (
            f" | Yayılım: {sp['compass']} ({sp['azimuth_deg']:.0f}°)"
            if (is_nadir and sp.get("active") and sp.get("azimuth_deg") is not None)
            else ""
        )
        rows.append(
            {
                "Nokta Türü": "Yangın Merkezi",
                "Durum": "YANGIN AKTİF" if tel["fire_active"] else "NORMAL",
                "Enlem (Lat)": f"{tel['fire_centroid_gps'][0]:.6f}",
                "Boylam (Lon)": f"{tel['fire_centroid_gps'][1]:.6f}",
                "Detay": f"Ateş: %{tel['fire_area_pct']:.2f}{sp_det}",
            }
        )

    sp = tel.get("spread_risk", {})
    if is_nadir and sp.get("active") and sp.get("risk_polygon_gps"):
        poly = sp["risk_polygon_gps"]
        avg_lat = sum(p[0] for p in poly) / len(poly)
        avg_lon = sum(p[1] for p in poly) / len(poly)
        rk_area = f"{sp['risk_area_m2']:.0f} m²" if sp.get("risk_area_m2") is not None else f"%{sp['risk_area_pct']:.1f}"
        rows.append(
            {
                "Nokta Türü": "İleri Riskli Bölge (Yayılım Önü)",
                "Durum": f"YÖN: {sp['compass']}",
                "Enlem (Lat)": f"{avg_lat:.6f}",
                "Boylam (Lon)": f"{avg_lon:.6f}",
                "Detay": f"Tahmini Tehdit Alanı: {rk_area}",
            }
        )

    for idx, ws in enumerate(tel.get("water_sources", [])[:3], start=1):
        gps = ws.get("gps")
        dist_s = f" | Yangına: {ws['distance_to_fire_m']:.0f} m" if ws.get("distance_to_fire_m") is not None else ""
        area_s = f"Alan: {ws['area_m2']:.0f} m²" if ws.get("area_m2") is not None else f"Alan: %{ws['area_pct']:.2f}"
        rows.append(
            {
                "Nokta Türü": f"Su İkmal Kaynağı #{idx}",
                "Durum": "DOĞRULANDI",
                "Enlem (Lat)": f"{gps[0]:.6f}" if gps else "-",
                "Boylam (Lon)": f"{gps[1]:.6f}" if gps else "-",
                "Detay": f"{area_s}{dist_s}",
            }
        )

    hlz = tel["hlz"]
    if is_nadir and hlz["found"] and hlz["gps"] is not None:
        dist_s = f"Yangına: {hlz['distance_to_fire_m']:.0f} m" if hlz.get("distance_to_fire_m") is not None else "Temiz Saha"
        rows.append(
            {
                "Nokta Türü": "Güvenli Bölge (HLZ)",
                "Durum": hlz["risk_status"],
                "Enlem (Lat)": f"{hlz['gps'][0]:.6f}",
                "Boylam (Lon)": f"{hlz['gps'][1]:.6f}",
                "Detay": f"Yarıçap: {hlz['radius_m'] or 0:.1f} m | {dist_s}",
            }
        )

    for idx, det in enumerate(tel["living_detections"], start=1):
        gps = det["gps"]
        rows.append(
            {
                "Nokta Türü": f"Canlı/Araç #{idx} ({det['group_tr']})",
                "Durum": "RİSK BÖLGESİ" if det["in_danger_zone"] else "GÜVENLİ",
                "Enlem (Lat)": f"{gps[0]:.6f}" if gps else "-",
                "Boylam (Lon)": f"{gps[1]:.6f}" if gps else "-",
                "Detay": f"Sınıf: {det['label']} | Güven: {det['conf']:.2f}",
            }
        )

    return pd.DataFrame(rows)


def render_pydeck_world_map(tel: dict[str, Any] | None, uav_trail: list[list[float]]) -> None:
    """Render interactive PyDeck satellite tactical GIS map with FOV, forward risk polygon, HLZ, fire, and water."""
    if tel is None:
        st.info("Görev başlatıldığında uydu altlıklı etkileşimli GPS haritası burada görüntülenecektir.")
        return

    uav = tel["uav_telemetry"]
    is_nadir = bool(tel.get("view_mode", {}).get("is_nadir", True))
    layers: list[Any] = [
        pdk.Layer(
            "TileLayer",
            data=ESRI_SATELLITE_TILES,
            min_zoom=0,
            max_zoom=19,
            tile_size=256,
        )
    ]

    # Camera Ground FOV Footprint Polygon
    footprint_gps = tel.get("footprint_gps", [])
    if len(footprint_gps) >= 3:
        fov_lonlat = [[pt[1], pt[0]] for pt in footprint_gps]
        layers.append(
            pdk.Layer(
                "PolygonLayer",
                data=[{"polygon": fov_lonlat, "name": "İHA Kamera Görüş Ayak İzi (FOV)", "lat": uav["lat"], "lon": uav["lon"]}],
                get_polygon="polygon",
                get_fill_color=[0, 195, 255, 42],
                get_line_color=[0, 225, 255, 210],
                line_width_min_pixels=2,
                pickable=True,
            )
        )

    # Forward Risk Sector Polygon ahead of advancing fire (Nadir Only)
    sp = tel.get("spread_risk", {})
    risk_gps = sp.get("risk_polygon_gps", [])
    if is_nadir and sp.get("active") and len(risk_gps) >= 3:
        risk_lonlat = [[pt[1], pt[0]] for pt in risk_gps]
        layers.append(
            pdk.Layer(
                "PolygonLayer",
                data=[
                    {
                        "polygon": risk_lonlat,
                        "name": f"İleri Riskli Bölge (Yayılım: {sp['compass']})",
                        "lat": risk_gps[0][0],
                        "lon": risk_gps[0][1],
                    }
                ],
                get_polygon="polygon",
                get_fill_color=[255, 115, 20, 115],
                get_line_color=[255, 195, 0, 235],
                line_width_min_pixels=2,
                pickable=True,
            )
        )

    if len(uav_trail) >= 2:
        layers.append(
            pdk.Layer(
                "PathLayer",
                data=[{"path": uav_trail, "name": "İHA Uçuş İzi", "lat": uav["lat"], "lon": uav["lon"]}],
                get_path="path",
                get_color=[0, 225, 255, 215],
                width_min_pixels=3,
            )
        )

    markers: list[dict[str, Any]] = [
        {"name": "İHA Platformu", "lat": uav["lat"], "lon": uav["lon"], "color": [0, 220, 255, 240], "radius": 8}
    ]
    if tel.get("fire_centroid_gps"):
        markers.append(
            {
                "name": "Aktif Yangın Merkezi",
                "lat": tel["fire_centroid_gps"][0],
                "lon": tel["fire_centroid_gps"][1],
                "color": [255, 48, 28, 245],
                "radius": 13,
            }
        )
    for idx, ws in enumerate(tel.get("water_sources", [])[:3], start=1):
        if ws.get("gps"):
            markers.append(
                {
                    "name": f"Su İkmal Kaynağı #{idx}",
                    "lat": ws["gps"][0],
                    "lon": ws["gps"][1],
                    "color": [40, 165, 255, 235],
                    "radius": 12,
                }
            )
    hlz = tel["hlz"]
    if is_nadir and hlz.get("found") and hlz.get("gps"):
        hlz_rad_m = max(10.0, float(hlz.get("radius_m") or 12.0))
        markers.append(
            {
                "name": f"Güvenli Bölge / HLZ ({hlz['risk_status']})",
                "lat": hlz["gps"][0],
                "lon": hlz["gps"][1],
                "color": [55, 235, 105, 215],
                "radius": hlz_rad_m,
            }
        )
    for idx, det in enumerate(tel.get("living_detections", []), start=1):
        if det.get("gps"):
            markers.append(
                {
                    "name": f"Canlı/Araç #{idx} ({det['label']})",
                    "lat": det["gps"][0],
                    "lon": det["gps"][1],
                    "color": [255, 50, 50, 240] if det.get("in_danger_zone") else [255, 95, 255, 235],
                    "radius": 9,
                }
            )

    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=markers,
            get_position=["lon", "lat"],
            get_fill_color="color",
            get_line_color=[255, 255, 255, 200],
            stroked=True,
            line_width_min_pixels=1,
            get_radius="radius",
            radius_min_pixels=6,
            radius_max_pixels=28,
            pickable=True,
        )
    )

    deck = pdk.Deck(
        map_style=None,
        initial_view_state=pdk.ViewState(
            latitude=uav["lat"],
            longitude=uav["lon"],
            zoom=16.3,
            pitch=28,
        ),
        layers=layers,
        tooltip={"text": "{name}\nLat: {lat}\nLon: {lon}"},
    )
    st.pydeck_chart(deck, width="stretch")


def main() -> None:
    cfg = load_mission_config()
    video_dir = resolve_project_path(cfg.get("pipeline", {}).get("default_video_dir", "test_videos"))
    output_dir = resolve_project_path(cfg.get("pipeline", {}).get("output_dir", "runs/missions"))

    st.markdown(
        """
        <div class="gcs-header">
            <div>
                <div class="gcs-title">🛰️ İHA ORMAN YANGINI YER KONTROL İSTASYONU (GCS)</div>
                <div class="gcs-subtitle">
                    Yangın Segmentasyonu · Yanmış→Yanmamış Fiziksel Yayılım & Riskli Bölge · Dikey Görüş Kilitli Güvenli Bölge (HLZ) · Doğrulanmış Su İkmali · Kartografik Haritalama
                </div>
            </div>
            <div class="gcs-badge">JETSON NANO / ORIN READY · &lt;500MB VRAM</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("### 🎛️ Görev Kontrol Paneli")
    available_videos = list_test_videos(video_dir)
    video_names = [v.name for v in available_videos]

    with st.sidebar.expander("🎬 Video Kaynağı", expanded=True):
        source_mode = st.radio("Kaynak Seçimi", ["Kayıtlı Test Videoları", "Yeni Video Yükle"])
        selected_video_path: Path | None = None

        if source_mode == "Kayıtlı Test Videoları":
            if video_names:
                chosen = st.selectbox("Test Videosu", video_names)
                selected_video_path = video_dir / chosen
            else:
                st.warning("test_videos/ klasöründe video bulunamadı.")
        else:
            uploaded = st.file_uploader("İHA Videosu Yükle", type=["mp4", "avi", "mov", "mkv"])
            if uploaded is not None:
                tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix)
                tmp_file.write(uploaded.read())
                tmp_file.close()
                selected_video_path = Path(tmp_file.name)

        selected_video_frames = 0
        if selected_video_path is not None and selected_video_path.exists():
            meta_cap = cv2.VideoCapture(str(selected_video_path))
            if meta_cap.isOpened():
                vw = int(meta_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                vh = int(meta_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                vfps = meta_cap.get(cv2.CAP_PROP_FPS) or 25.0
                selected_video_frames = int(meta_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                vdur = selected_video_frames / max(vfps, 1.0)
                st.caption(f"🎞️ **{vw}×{vh}** · {vfps:.1f} FPS · **{selected_video_frames} kare** ({vdur:.1f} sn)")
            meta_cap.release()

    with st.sidebar.expander("🎯 Algılama & Dikey Kamera Modu", expanded=True):
        profile_map = {
            "Tam İstasyon — GCS (640px · SAHI + SegFormer)": "gcs_workstation",
            "Jetson Orin Nano/NX (512px · Tek Geçiş FP16)": "orin_nx",
            "Jetson Nano 4GB (416px · Sıfır-VRAM Spektral Arazi)": "edge_nano",
        }
        profile_label = st.selectbox(
            "⚡ Donanım / Görev Profili",
            list(profile_map.keys()),
            index=0,
            help="Jetson Nano 4GB profili SegFormer ve SAHI'yi devre dışı bırakıp 416px çıkarım ve sıfır-VRAM spektral arazi/su motorunu çalıştırır.",
        )
        selected_profile = profile_map[profile_label]
        nadir_only_mode = st.checkbox(
            "Sadece Dikey Görüntüde Yayılım & Güvenli Bölge",
            value=bool(cfg.get("analysis", {}).get("view_gating", {}).get("nadir_only_tactical", True)),
            help="Açık olduğunda yayılım yönü, ileri riskli bölge ve güvenli bölge (HLZ) yalnızca İHA dikey/kuşbakışı açıdayken gösterilir; eğik ufuk görüntülerinde otomatik gizlenir.",
        )
        conf_thresh = st.slider("Yangın Güven Eşiği (conf)", 0.15, 0.80, float(cfg["models"]["fire_seg"]["conf"]), 0.05)
        detect_smoke = st.checkbox(
            "Duman Tespiti (Smoke)",
            value=bool(cfg["models"]["fire_seg"].get("detect_smoke", False)),
            help="İsteğe bağlı duman maskesi. Kapalıyken yalnızca aktif alev ve fiziksel yayılım gösterilir.",
        )
        living_conf = st.slider("Canlı/Araç Güven Eşiği", 0.25, 0.85, float(cfg["models"]["living"]["conf"]), 0.05)
        use_sahi = st.checkbox("SAHI Küçük Hedef Tespiti", value=bool(cfg["models"]["living"]["use_sahi"]))
        enable_terrain = st.checkbox("Arazi & Su Segmentasyonu", value=bool(cfg["models"]["terrain"]["enabled"]))

    with st.sidebar.expander("🗺️ Haritalandırma & Performans", expanded=True):
        map_mode = st.selectbox(
            "Sağ Panel Harita Modu",
            [
                "2D Kartografik Taktik Harita",
                "GPS Dünya Radarı (ENU İz & Risk)",
                "Homografi Ortofoto Mozaik",
            ],
            index=0,
        )
        alt_m = st.slider("İHA İrtifası (m)", 30, 400, int(cfg["georeferencing"]["default_alt_m"]), 10)
        fire_buffer_px = st.slider("Yangın Güvenlik Tamponu (px)", 15, 100, int(cfg["analysis"]["hlz"]["fire_buffer_px"]), 5)
        res_choice = st.selectbox(
            "İşleme Çözünürlüğü",
            ["640px (Ultra Hızlı)", "960px (HD - Önerilen)", "Orijinal"],
            index=1,
        )
        proc_width_map: dict[str, int] = {
            "640px (Ultra Hızlı)": 640,
            "960px (HD - Önerilen)": 960,
            "Orijinal": 0,
        }
        proc_max_width = proc_width_map[res_choice]

        frame_step = st.select_slider(
            "Oynatma Hızı (Kare Atlama)",
            options=[1, 2, 3, 4],
            value=2 if selected_video_frames > 400 else 1,
            format_func=lambda x: f"{x}x ({'Her Kare' if x == 1 else f'{x} Karede 1'})",
        )
        process_full_video = st.checkbox("Videonun Tamamını İşle", value=True)
        if process_full_video:
            max_frames: int | None = None
        else:
            slider_max = max(300, selected_video_frames) if selected_video_frames > 0 else 1000
            default_limit = min(slider_max, max(60, selected_video_frames // 2 if selected_video_frames > 0 else 150))
            max_frames = st.slider("Maksimum İşlenecek Kare", 15, slider_max, default_limit, 15)

        save_outputs = st.checkbox("MP4 Video & JSON Rapor Kaydet", value=True)

        preview_gsd = GeoReferencer().compute_gsd(
            UAVTelemetry(lat=37.1833, lon=28.3667, alt_m=float(alt_m)),
            frame_w=640,
            frame_h=480,
        )
        st.caption(f"📐 Tahmini GSD (640px): **{preview_gsd:.3f} m/px** ({preview_gsd * 100:.1f} cm/px)")

    run_clicked = st.sidebar.button("🚀 Görevi Başlat", type="primary", width="stretch")

    # Top KPI Strip
    kpi_placeholder = st.empty()
    last_tel: dict[str, Any] | None = st.session_state.get("last_telemetry")
    render_kpi_strip(kpi_placeholder, last_tel, detect_smoke=detect_smoke)

    # Main Dual Panel
    col_hud, col_map = st.columns([1.32, 1.0])
    with col_hud:
        st.markdown('<div class="panel-bar">🎥 CANLI İHA TAKTİK HUD</div>', unsafe_allow_html=True)
        hud_placeholder = st.empty()
    with col_map:
        st.markdown(f'<div class="panel-bar">🗺️ {map_mode.upper()}</div>', unsafe_allow_html=True)
        map_placeholder = st.empty()

    progress_bar = st.progress(0.0, text="Görev başlatılmaya hazır.")

    if run_clicked:
        if selected_video_path is None or not selected_video_path.exists():
            st.error("Lütfen geçerli bir video dosyası seçin veya yükleyin.")
        else:
            engine = get_mission_engine()
            engine.reset()

            cap = cv2.VideoCapture(str(selected_video_path))
            if not cap.isOpened():
                st.error(f"Video açılamadı: {selected_video_path}")
            else:
                vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                effective_fps = vid_fps / float(frame_step)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if max_frames is None:
                    target_raw_frames = total_frames if total_frames > 0 else 10_000
                else:
                    target_raw_frames = min(max_frames, total_frames) if total_frames > 0 else max_frames

                output_dir.mkdir(parents=True, exist_ok=True)
                tag = datetime.now().strftime("%Y%m%d_%H%M%S")
                video_out_path = output_dir / f"gcs_{selected_video_path.stem}_{tag}.mp4"
                json_out_path = output_dir / f"gcs_{selected_video_path.stem}_{tag}_report.json"

                writer: cv2.VideoWriter | None = None
                frame_records: list[dict[str, Any]] = []
                alert_log: list[str] = []
                uav_trail: list[list[float]] = []
                last_out = None
                processed_count = 0
                raw_idx = 0
                want_mosaic = map_mode == "Homografi Ortofoto Mozaik"

                try:
                    while raw_idx < target_raw_frames:
                        ret, frame = cap.read()
                        if not ret:
                            break

                        out = engine.process_frame(
                            frame_bgr=frame,
                            frame_idx=processed_count,
                            video_fps=effective_fps,
                            conf_override=conf_thresh,
                            detect_smoke_override=detect_smoke,
                            living_conf_override=living_conf,
                            use_sahi_override=use_sahi,
                            enable_terrain_override=enable_terrain,
                            nadir_only_override=nadir_only_mode,
                            profile_override=selected_profile,
                            alt_m_override=float(alt_m),
                            fire_buffer_px_override=int(fire_buffer_px),
                            max_proc_width_override=proc_max_width,
                            render_combined=save_outputs,
                            render_mosaic=want_mosaic or save_outputs,
                        )
                        last_out = out

                        if save_outputs:
                            if writer is None:
                                ch, cw = out.combined_frame.shape[:2]
                                writer = cv2.VideoWriter(
                                    str(video_out_path),
                                    cv2.VideoWriter_fourcc(*"mp4v"),
                                    effective_fps,
                                    (cw, ch),
                                )
                            writer.write(out.combined_frame)

                        tel_dict = out.telemetry.to_dict()
                        frame_records.append(tel_dict)
                        u_tel = tel_dict["uav_telemetry"]
                        uav_trail.append([u_tel["lon"], u_tel["lat"]])
                        for a in out.telemetry.alerts:
                            entry = f"[Kare {raw_idx:04d}] {a}"
                            alert_log.append(entry)

                        if map_mode == "GPS Dünya Radarı (ENU İz & Risk)":
                            right_img = out.world_map_frame
                        elif map_mode == "Homografi Ortofoto Mozaik" and out.mosaic_frame is not None:
                            right_img = out.mosaic_frame
                        else:
                            right_img = out.tactical_map_frame

                        hud_placeholder.image(_encode_jpeg_bytes(out.hud_frame, quality=84), width="stretch")
                        map_placeholder.image(_encode_jpeg_bytes(right_img, quality=86), width="stretch")

                        if processed_count % 4 == 0:
                            render_kpi_strip(kpi_placeholder, tel_dict, detect_smoke=detect_smoke)
                            vm_code = tel_dict["view_mode"]["mode_code"]
                            progress_bar.progress(
                                min(1.0, (raw_idx + 1) / max(target_raw_frames, 1)),
                                text=f"Kare {raw_idx + 1}/{target_raw_frames} ({frame_step}x) · Mod: {vm_code} · Hız: {out.telemetry.fps:.1f} FPS",
                            )

                        processed_count += 1
                        raw_idx += 1
                        for _ in range(frame_step - 1):
                            if raw_idx >= target_raw_frames or not cap.grab():
                                break
                            raw_idx += 1
                finally:
                    cap.release()
                    if writer is not None:
                        writer.release()

                if frame_records:
                    render_kpi_strip(kpi_placeholder, frame_records[-1], detect_smoke=detect_smoke)

                if save_outputs:
                    report_data = {
                        "mission_timestamp": tag,
                        "source_video": selected_video_path.name,
                        "processed_frames": len(frame_records),
                        "frame_step": frame_step,
                        "settings": {
                            "conf": conf_thresh,
                            "detect_smoke": detect_smoke,
                            "nadir_only_mode": nadir_only_mode,
                            "living_conf": living_conf,
                            "use_sahi": use_sahi,
                            "enable_terrain": enable_terrain,
                            "alt_m": alt_m,
                            "fire_buffer_px": fire_buffer_px,
                            "proc_max_width": proc_max_width,
                            "process_full_video": process_full_video,
                        },
                        "frames": frame_records,
                    }
                    with open(json_out_path, "w", encoding="utf-8") as fh:
                        json.dump(report_data, fh, ensure_ascii=False, indent=2)
                    st.session_state["video_out_path"] = str(video_out_path)
                    st.session_state["json_out_path"] = str(json_out_path)
                else:
                    st.session_state["video_out_path"] = None
                    st.session_state["json_out_path"] = None

                st.session_state["last_telemetry"] = frame_records[-1] if frame_records else None
                st.session_state["uav_trail"] = uav_trail[-400:]
                st.session_state["alert_log"] = alert_log[-40:]
                st.session_state["last_hud"] = (
                    _encode_jpeg_bytes(last_out.hud_frame, quality=86) if last_out is not None else None
                )
                st.session_state["last_tactical_map"] = (
                    _encode_jpeg_bytes(last_out.tactical_map_frame, quality=86) if last_out is not None else None
                )
                st.session_state["last_world_map"] = (
                    _encode_jpeg_bytes(last_out.world_map_frame, quality=86) if last_out is not None else None
                )
                st.session_state["last_mosaic_map"] = (
                    _encode_jpeg_bytes(last_out.mosaic_frame, quality=86)
                    if (last_out is not None and last_out.mosaic_frame is not None)
                    else None
                )
                progress_bar.progress(1.0, text=f"Görev tamamlandı ({len(frame_records)} kare analiz edildi).")
    else:
        if st.session_state.get("last_hud") is not None:
            hud_placeholder.image(st.session_state["last_hud"], width="stretch")
        else:
            hud_placeholder.info("Sol kontrol panelinden video seçip **🚀 Görevi Başlat** butonuna tıklayın.")

        if map_mode == "GPS Dünya Radarı (ENU İz & Risk)" and st.session_state.get("last_world_map") is not None:
            map_placeholder.image(st.session_state["last_world_map"], width="stretch")
        elif map_mode == "Homografi Ortofoto Mozaik" and st.session_state.get("last_mosaic_map") is not None:
            map_placeholder.image(st.session_state["last_mosaic_map"], width="stretch")
        elif st.session_state.get("last_tactical_map") is not None:
            map_placeholder.image(st.session_state["last_tactical_map"], width="stretch")
        else:
            map_placeholder.info("Kartografik 2D Harita, GPS Dünya Radarı ve Ortofoto Mozaik görev sırasında canlı güncellenir.")

    # Bottom Tactical Intelligence Tabs
    st.markdown("---")
    tab_gis, tab_gps, tab_alerts, tab_export = st.tabs(
        [
            "🌍 Uydu Destekli GPS & Taktik Harita",
            "📍 Kritik GPS Koordinatları",
            "🚨 Risk & Durum Logları",
            "💾 Görev Çıktıları & İndirme",
        ]
    )

    current_tel = st.session_state.get("last_telemetry")
    with tab_gis:
        c_g1, c_g2 = st.columns([1.42, 1.0])
        with c_g1:
            render_pydeck_world_map(current_tel, st.session_state.get("uav_trail", []))
        with c_g2:
            if st.session_state.get("last_world_map") is not None:
                st.image(st.session_state["last_world_map"], caption="Kalıcı GPS Dünya Radarı (ENU)", width="stretch")
            if st.session_state.get("last_mosaic_map") is not None:
                st.image(st.session_state["last_mosaic_map"], caption="Homografi Ortofoto Mozaik", width="stretch")

    with tab_gps:
        df_gps = build_gps_table(current_tel)
        st.dataframe(df_gps, width="stretch", hide_index=True)

    with tab_alerts:
        logs = st.session_state.get("alert_log", [])
        if not logs:
            st.caption("Henüz kayıtlı taktik risk uyarısı yok.")
        else:
            for item in reversed(logs[-25:]):
                cls = "crit" if "KRİTİK" in item else ("warn" if "UYARI" in item else "")
                st.markdown(f'<div class="alert-box {cls}">{item}</div>', unsafe_allow_html=True)

    with tab_export:
        vid_out = st.session_state.get("video_out_path")
        js_out = st.session_state.get("json_out_path")
        c_dl1, c_dl2 = st.columns(2)
        if vid_out and Path(vid_out).exists():
            with open(vid_out, "rb") as vf:
                c_dl1.download_button(
                    label="🎬 İşlenmiş Taktik Videoyu İndir (.mp4)",
                    data=vf.read(),
                    file_name=Path(vid_out).name,
                    mime="video/mp4",
                    width="stretch",
                )
        else:
            c_dl1.caption("İşlenmiş yan yana (HUD + Kartografik Harita) video görev sonunda burada indirilebilir.")

        if js_out and Path(js_out).exists():
            with open(js_out, "rb") as jf:
                c_dl2.download_button(
                    label="📄 JSON Görev Raporunu İndir (.json)",
                    data=jf.read(),
                    file_name=Path(js_out).name,
                    mime="application/json",
                    width="stretch",
                )
        else:
            c_dl2.caption("Zaman damgalı JSON telemetri raporu görev sonunda burada indirilebilir.")


if __name__ == "__main__":
    main()
