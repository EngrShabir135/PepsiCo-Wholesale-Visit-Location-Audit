import datetime as _dt
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

SHEET = "PEPSICO Wholesale Rates"
COLS = {"city": "1.0 City", "auditor": "1.1 Auditor Name", "id": "1.2 Wholesaler ID",
        "name": "Wholesaler Name", "lat": "_1.4 Shop Location (Lat / Long)_latitude",
        "lon": "_1.4 Shop Location (Lat / Long)_longitude",
        "acc": "_1.4 Shop Location (Lat / Long)_precision",
        "date": "2.0 Survey Date", "start": "start"}
RED, GREEN, BLUE = "#e32934", "#16a34a", "#004b93"
BILLS = ["COKE", "PEPSI", "NESTLE", "RED BULL", "SPARKLETT", "COLA NEXT", "GOURMET", "PAKOLA"]

# Corrected master locations (Islamabad & Peshawar): store ID -> (lat, lon)
CORRECTED_GPS = {
    "ISB-001": (33.572865, 73.05323), "ISB-002": (33.5462601, 73.03646),
    "ISB-003": (33.5784871, 73.0323352), "ISB-004": (33.5605851, 73.0273196),
    "ISB-005": (33.6199107, 73.051511), "ISB-006": (33.570222, 73.14345900000001),
    "ISB-007": (33.57222346, 73.03817789), "ISB-008": (33.48104561, 73.0306253),
    "ISB-009": (33.5128928, 73.1706995), "ISB-010": (33.6151317, 73.0540214),
    "ISB-011": (33.5961044, 72.9759979), "ISB-012": (33.6259004, 73.12009101),
    "ISB-013": (33.5631383, 73.1546873), "ISB-014": (33.6166201, 73.0556702),
    "ISB-015": (33.6672158, 73.095402), "ISB-016": (33.699462, 73.04127),
    "ISB-017": (33.629482, 73.041196), "ISB-018": (33.644784, 73.05855),
    "ISB-019": (33.555537, 73.054449), "ISB-020": (33.025349, 73.607834),
    "ISB-021": (33.627227, 73.127937), "ISB-022": (33.626318, 73.121113),
    "ISB-023": (33.570692, 73.143589), "PSH-001": (34.018692, 71.578869),
    "PSH-002": (34.018678, 71.578552), "PSH-003": (34.018678, 71.578552),
    "PSH-004": (34.018678, 71.578552), "PSH-005": (34.018678, 71.578552),
    "PSH-006": (34.018678, 71.578552), "PSH-007": (34.018678, 71.578552),
    "PSH-008": (34.018678, 71.578552), "PSH-009": (34.018678, 71.578552),
    "PSH-010": (34.018678, 71.578552), "PSH-011": (34.018678, 71.578552),
    "PSH-012": (34.018678, 71.578552), "PSH-013": (34.018678, 71.578552),
    "PSH-014": (34.018678, 71.578552), "PSH-015": (34.018678, 71.578552),
    "PSH-016": (34.018678, 71.578552), "PSH-017": (34.018678, 71.578552),
    "PSH-018": (34.018678, 71.578552), "PSH-019": (34.014617, 71.580457),
    "PSH-020": (34.014436, 71.580828), "PSH-021": (34.014552, 71.580467),
}

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 2 * 6371000 * np.arcsin(np.sqrt(a))

@st.cache_data
def read_gps(data):
    """Corrected GPS list with columns 'Outlet -Code', 'LAT', 'LONG'."""
    g = pd.read_excel(io.BytesIO(data))
    g.columns = [str(c).strip().upper() for c in g.columns]
    g = g[["OUTLET -CODE", "LAT", "LONG"]].copy()
    g[["LAT", "LONG"]] = g[["LAT", "LONG"]].apply(pd.to_numeric, errors="coerce")
    g = g.dropna()
    return {str(i).strip().upper(): (a, o) for i, a, o in g.itertuples(index=False)}

@st.cache_data
def load(data):
    raw = pd.read_excel(io.BytesIO(data), sheet_name=SHEET)
    df = raw[list(COLS.values())].rename(columns={v: k for k, v in COLS.items()})
    bill_cols = [c for c in raw.columns if str(c).startswith("2.1 Bills Available/")]
    df["bill_company"] = raw[bill_cols].apply(
        lambda r: next((c.split("/", 1)[1] for c in bill_cols if r[c] == 1), None), axis=1) if bill_cols else None
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    for c in ("lat", "lon", "acc"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["id"] = df["id"].astype("string").str.strip().str.upper()
    bad = df[["id", "date", "lat", "lon"]].isna().any(axis=1)
    return df[~bad].copy(), int(bad.sum())

def build_visits(df, limit, fixed):
    """One visit = one store on one date. Master = corrected GPS if listed, else first visit."""
    keys = ["id", "date"]
    v = df.groupby(keys, as_index=False).agg(
        city=("city", "first"), name=("name", "first"),
        auditor=("auditor", lambda s: ", ".join(sorted(set(s.dropna().astype(str))))),
        lat=("lat", "median"), lon=("lon", "median"), acc=("acc", "median"), rows=("lat", "size"))
    m = df.merge(v[keys + ["lat", "lon"]], on=keys, suffixes=("", "_v"))
    m["spread"] = haversine(m.lat, m.lon, m.lat_v, m.lon_v)
    v = v.merge(m.groupby(keys, as_index=False)["spread"].max(), on=keys)
    v = v.sort_values(keys).reset_index(drop=True)
    g = v.groupby("id")
    v["visit_no"] = g.cumcount() + 1
    for c in ("date", "lat", "lon", "auditor"):
        v["master_" + c] = g[c].transform("first")
    fx = v.id.isin(list(fixed))
    v.loc[fx, "master_lat"] = [fixed[i][0] for i in v.id[fx]]
    v.loc[fx, "master_lon"] = [fixed[i][1] for i in v.id[fx]]
    v.loc[fx, "master_date"] = pd.NaT
    v.loc[fx, "master_auditor"] = "Corrected GPS list"
    v["source"] = np.where(fx, "Corrected GPS list", "First visit")
    v["compared"] = fx | (v.visit_no > 1)  # corrected stores: first visit is checked too
    v["distance_m"] = haversine(v.master_lat, v.master_lon, v.lat, v.lon).round(1)
    v["status"] = np.select([~v.compared, v.distance_m > limit], ["Master", "Outside"], "Within")
    return v

def master_text(r):
    if r.source == "First visit":
        return f"master visit {r.master_date:%d %b} by {r.master_auditor}"
    return f"corrected master {r.master_lat:.6f}, {r.master_lon:.6f}"

def store_summary(v):
    rows = []
    for sid, s in v.groupby("id"):
        checked = s[s.compared]
        out = checked[checked.status == "Outside"]
        first = s.iloc[0]
        if checked.empty:
            result, text = "Only one visit", f"Only the master visit ({first.date:%d %b}) in these dates; nothing to compare."
        else:
            result = "Flagged" if len(out) else "OK"
            parts = [f"{r.date:%d %b}: {r.distance_m:,.0f} m ({r.auditor})" for r in out.itertuples()]
            text = (master_text(first).capitalize() + ". " +
                    ("Beyond limit on " + "; ".join(parts) if parts
                     else f"All {len(checked)} checked visit(s) within limit."))
        rows.append({"Store ID": sid, "Store": first["name"], "City": first.city, "Visits": len(s),
                     "Master lat": first.master_lat, "Master lon": first.master_lon,
                     "Master source": first.source, "Outside visits": len(out),
                     "Max distance (m)": checked.distance_m.max(), "Result": result, "Summary": text})
    return pd.DataFrame(rows).sort_values("Max distance (m)", ascending=False, na_position="last")

def nice(v):
    t = v[["id", "name", "city", "visit_no", "source", "master_date", "master_auditor", "date", "auditor",
           "distance_m", "status", "acc", "spread", "lat", "lon", "master_lat", "master_lon", "rows"]].copy()
    for c in ("date", "master_date"):
        t[c] = t[c].dt.strftime("%d-%b-%Y").fillna("-")
    t[["acc", "spread"]] = t[["acc", "spread"]].round(1)
    t.columns = ["Store ID", "Store", "City", "Visit #", "Master source", "Master date", "Master auditor",
                 "Visit date", "Auditor", "Distance (m)", "Status", "GPS accuracy (m)",
                 "Same-day spread (m)", "Lat", "Lon", "Master lat", "Master lon", "Rows"]
    return t

def master_data(v):
    """One row per store: the location every visit is compared with."""
    f = v[v.visit_no == 1]  # v is sorted by store and date
    t = pd.DataFrame({
        "Store ID": f.id, "Store": f["name"], "City": f.city,
        "Master lat": f.master_lat, "Master long": f.master_lon, "Master source": f.source,
        "First visit date": f.date.dt.strftime("%d-%b-%Y"), "First visit auditor": f.auditor})
    t["Map"] = [f"https://www.google.com/maps?q={a:.6f},{o:.6f}" for a, o in zip(f.master_lat, f.master_lon)]
    return t

def weekly_table(raw, target, today, base=None):
    """`today` = (start, end) of the present week. Earlier weeks are 7-day blocks counted back
    from its start; later weeks continue after its end. Achieved = number of bill entries."""
    base = raw if base is None else base
    ps, pe = (pd.Timestamp(x).normalize() for x in today)
    first, last = base.date.min(), base.date.max()
    spans = [(ps, pe)]
    s0 = ps
    while s0 > first:
        s0 -= pd.Timedelta(days=7)
        spans.insert(0, (s0, s0 + pd.Timedelta(days=6)))
    e0 = pe
    while e0 < last:
        spans.append((e0 + pd.Timedelta(days=1), e0 + pd.Timedelta(days=7)))
        e0 += pd.Timedelta(days=7)
    month_count, weeks = {}, []
    for i, (st_, en) in enumerate(spans):
        m = st_.strftime("%b")
        month_count[m] = month_count.get(m, 0) + 1
        weeks.append((i, f"{m}W{month_count[m]}", st_, en))
    city_auditor = base.groupby("city").auditor.agg(lambda s: ", ".join(sorted(set(s.dropna().astype(str)))))
    rows = []
    for i, label, a, b in weeks:
        w = raw[(raw.date >= a) & (raw.date <= b)]
        for city in sorted(base.city.dropna().unique()):
            c = w[w.city == city]
            aud = ", ".join(sorted(set(c.auditor.dropna().astype(str)))) or city_auditor[city]
            done = len(c)  # same as the Excel dashboard: every bill counts
            row = {"Week": label, "Date range": f"{a:%d %b} – {b:%d %b}", "City Name": city,
                   "Auditor Name": aud, "W.S Outlet Target": target, "Achieved": done,
                   "Balance": max(target - done, 0), "Achieved %": round(done / target * 100) if target else 0,
                   "No of bills": len(c), "Present week": a == ps, "_start": a, "_end": b}
            for k in BILLS:
                row[k] = int((c.bill_company == k).sum())
            rows.append(row)
    t = pd.DataFrame(rows)
    t.insert(0, "S.NO", range(1, len(t) + 1))
    return t

def card(col, label, value, color):
    col.markdown(f"<div class='kpi' style='border-top-color:{color}'><span>{label}</span>"
                 f"<b style='color:{color}'>{value}</b></div>", unsafe_allow_html=True)

st.set_page_config(page_title="PepsiCo Visit Location Audit", page_icon="📍", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(110deg,#004b93,#0a2a5e 65%,#e32934);color:#fff;padding:24px 28px;border-radius:16px;margin-bottom:16px}
.hero h1{color:#fff;margin:0;font-size:1.9rem}.hero p{margin:4px 0 0;opacity:.85}
.kpi{background:#fff;border-radius:12px;border-top:5px solid;padding:12px 16px;box-shadow:0 3px 12px #0002;margin-bottom:8px}
.kpi span{color:#555;font-size:.85rem;display:block}.kpi b{font-size:1.8rem}
</style><div class='hero'><h1>📍 PepsiCo Wholesale Visit Location Audit</h1>
<p>Master = corrected GPS (Islamabad, Peshawar) or the first visit (other stores).</p></div>""", unsafe_allow_html=True)

file = st.file_uploader("Upload the WS Daily Tracker (.xlsx)", type=["xlsx", "xlsm"])
if not file:
    st.info("Upload your tracker to start.")
    st.stop()
try:
    df, skipped = load(file.getvalue())
except (ValueError, KeyError) as e:
    st.error(f"Could not read sheet '{SHEET}' or a required column: {e}")
    st.stop()
if df.empty:
    st.warning("No rows with store ID, date and location.")
    st.stop()

limit = st.sidebar.number_input("Distance limit (metres)", 10, 5000, 50, 10)
fixed = dict(CORRECTED_GPS)
for f in st.sidebar.file_uploader("New corrected GPS files (optional)", type=["xlsx"], accept_multiple_files=True):
    try:
        fixed.update(read_gps(f.getvalue()))
    except (ValueError, KeyError) as e:
        st.sidebar.error(f"{f.name}: needs columns 'Outlet -Code', 'LAT', 'LONG' ({e})")
allv = build_visits(df, limit, fixed)  # masters are fixed before filtering
v, rawf = allv, df
target = st.sidebar.number_input("Weekly target per city", 1, 500, 20)
last = df.date.max().date()
friday = last - _dt.timedelta(days=(last.weekday() - 4) % 7)
pw_start = st.sidebar.date_input("Survey date – from", friday)
pw_end = st.sidebar.date_input("Survey date – to", last)
if pw_end < pw_start:
    st.sidebar.error("End date must be on or after the start date.")
    st.stop()
today = (pw_start, pw_end)
inrange = lambda d: d.between(pd.Timestamp(pw_start), pd.Timestamp(pw_end))
history = df  # all dates, used only for the week-by-week history
v, rawf = v[inrange(v.date)], rawf[inrange(rawf.date)]
if v.empty:
    st.warning("No visits between these survey dates.")
    st.stop()
for label, col in (("City", "city"), ("Auditor", "auditor"), ("Store ID", "id")):
    pick = st.sidebar.multiselect(label, sorted(v[col].astype(str).unique()))
    if pick:
        v = v[v[col].astype(str).isin(pick)]
        rawf = rawf[rawf[col].astype(str).isin(pick)]
        history = history[history[col].astype(str).isin(pick)]
if v.empty:
    st.warning("Nothing matches these filters.")
    st.stop()
if skipped:
    st.warning(f"{skipped} rows skipped (missing ID, date or location).")

summary = store_summary(v)
later, out = v[v.compared], v[v.status == "Outside"]
st.caption(f"Survey date: {pw_start:%d %b %Y} to {pw_end:%d %b %Y}")
k = st.columns(6)
card(k[5], "Bills", len(rawf), BLUE)
card(k[0], "Stores", v.id.nunique(), BLUE)
card(k[1], "Visits checked", len(later), BLUE)
card(k[2], f"Visits > {limit} m", len(out), RED)
card(k[3], "Flagged stores", out.id.nunique(), RED)
card(k[4], "Within limit", f"{(1-len(out)/len(later))*100:.0f}%" if len(later) else "–", GREEN)

t0, tm, td, tg, t1, t2, t3, t4, t5 = st.tabs(["📅 Weekly tracker", "📌 Master data", "📏 Distance comparison", "🗺 Difference map", "🚩 Flagged", "📊 Overview", "🏪 Store detail", "📋 Store summary", "🗂 All visits"])
with t0:
    st.caption("Only survey dates in the sidebar range are counted. Achieved = number of bills, as in the Excel dashboard.")
    wk = weekly_table(rawf, target, today, df)
    cw = wk[wk["Present week"]]
    a, b, c, d = st.columns(4)
    card(a, "Target (all cities)", int(cw["W.S Outlet Target"].sum()), BLUE)
    card(b, "Achieved", int(cw.Achieved.sum()), GREEN)
    card(c, "Balance", int(cw.Balance.sum()), RED)
    card(d, "Bills", int(cw["No of bills"].sum()), BLUE)
    show = ["S.NO", "Date range", "City Name", "Auditor Name", "W.S Outlet Target", "Achieved", "Balance",
            "Achieved %", "No of bills"] + BILLS
    st.dataframe(cw[show], hide_index=True, width="stretch",
                 column_config={"Achieved %": st.column_config.ProgressColumn(
                     "Achieved %", format="%d%%", min_value=0, max_value=100)})
    aud = rawf.groupby(["auditor", "city"]).agg(Stores=("id", "nunique"), Bills=("id", "size"),
                                                Visit_days=("date", "nunique")).reset_index()
    aud["Outside limit"] = [int(((v.auditor == a) & (v.city == c) & (v.status == "Outside")).sum())
                            for a, c in zip(aud.auditor, aud.city)]
    st.markdown("**Auditors in these dates**")
    st.dataframe(aud.rename(columns={"auditor": "Auditor", "city": "City", "Visit_days": "Visit days"}),
                 hide_index=True, width="stretch")
    with st.expander("Week-by-week history (all survey dates)"):
        hist = weekly_table(history, target, today, df)
        st.plotly_chart(px.bar(hist, x="Date range", y="Achieved", color="City Name", barmode="group",
                               title=f"Achieved (target {target} per city)"), width="stretch")
        st.dataframe(hist[["Week"] + show[1:]], hide_index=True, width="stretch")
with tm:
    st.caption("Master location of every store: corrected GPS for Islamabad and Peshawar, "
               "first visit for other stores. Date and auditor filters do not change this list.")
    md = master_data(allv)
    cities = st.multiselect("City (empty = all)", sorted(md.City.dropna().unique()), key="master_city")
    if cities:
        md = md[md.City.isin(cities)]
    st.markdown(f"**{len(md)} stores**")
    st.dataframe(md, hide_index=True, width="stretch", column_config={
        "Master lat": st.column_config.NumberColumn(format="%.6f"),
        "Master long": st.column_config.NumberColumn(format="%.6f"),
        "Map": st.column_config.LinkColumn(display_text="Open map")})
    st.download_button("⬇ Download master data", md.to_csv(index=False).encode("utf-8-sig"),
                       "master_data.csv", "text/csv")
with td:
    st.caption(f"Database (master) location compared with each visit. Change the distance limit "
               f"(now {limit} m) or other filters in the sidebar.")
    only_over = st.toggle(f"Show only visits more than {limit} m away", value=True)
    cmp = (out if only_over else later).sort_values("distance_m", ascending=False)
    st.markdown(f"**{len(cmp)} visit(s) · {cmp.id.nunique()} store(s)**")
    table = pd.DataFrame({
        "Store ID": cmp.id, "Store": cmp["name"], "City": cmp.city, "Auditor": cmp.auditor,
        "Visit date": cmp.date.dt.strftime("%d-%b-%Y"),
        "Database lat": cmp.master_lat, "Database long": cmp.master_lon,
        "Visit lat": cmp.lat, "Visit long": cmp.lon,
        "Distance (m)": cmp.distance_m,
        "Over limit by (m)": (cmp.distance_m - limit).clip(lower=0).round(1),
        "Result": cmp.status.map({"Outside": "🔴 Outside", "Within": "🟢 Within"})})
    coord = st.column_config.NumberColumn(format="%.6f")
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: coord for c in ("Database lat", "Database long", "Visit lat", "Visit long")})
with tg:
    if out.empty:
        st.success(f"No visit in this selection is more than {limit} m from its master location.")
    else:
        st.caption(f"Blue = actual shop (master). Red = new visit. Only visits more than {limit} m away.")
        far = out.sort_values("distance_m", ascending=False)
        names = dict(zip(far.id, far["name"]))
        a, b = st.columns([3, 1])
        one = a.selectbox("Shop", ["All shops"] + list(names),
                          format_func=lambda x: x if x == "All shops" else f"{x} · {names[x]}")
        style = b.radio("Map type", ["Street", "Satellite"], horizontal=True)
        m = far if one == "All shops" else far[far.id == one]
        fig = go.Figure()
        fig.add_trace(go.Scattermap(
            lat=[x for r in m.itertuples() for x in (r.master_lat, r.lat, None)],
            lon=[x for r in m.itertuples() for x in (r.master_lon, r.lon, None)],
            mode="lines", line=dict(color=RED, width=3), name="Difference", hoverinfo="skip"))
        for lat, lon, color, size, label, pos, tag in (
                ("master_lat", "master_lon", BLUE, 18, "Actual shop (master)", "top center", " (Master)"),
                ("lat", "lon", RED, 12, "New visit", "bottom center", " (Compared)")):
            text = [f"{r.id} · {r.name}<br>{label}<br>Visit {r.date:%d %b} by {r.auditor}"
                    f"<br>Difference: {r.distance_m:,.0f} m" for r in m.itertuples()]
            fig.add_trace(go.Scattermap(lat=m[lat], lon=m[lon], mode="markers+text", name=label,
                                        marker=dict(size=size, color=color), hovertext=text, hoverinfo="text",
                                        text=[f"{r.id} {r.name}{tag}" for r in m.itertuples()],
                                        textposition=pos, textfont=dict(size=14, color=color)))
        lats, lons = pd.concat([m.lat, m.master_lat]), pd.concat([m.lon, m.master_lon])
        span = max(lats.max() - lats.min(), lons.max() - lons.min(), 0.001)
        cfg = dict(center=dict(lat=(lats.max() + lats.min()) / 2, lon=(lons.max() + lons.min()) / 2),
                   zoom=float(np.clip(np.log2(360 / span) - 0.3, 3, 17)), style="open-street-map")
        if style == "Satellite":
            cfg.update(style="carto-positron", layers=[dict(
                below="traces", sourcetype="raster", sourceattribution="Esri World Imagery",
                source=["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"])])
        fig.update_layout(map=cfg, height=600, margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch", config={"scrollZoom": True})
        links = [f"https://www.google.com/maps/dir/{r.master_lat},{r.master_lon}/{r.lat},{r.lon}"
                 for r in m.itertuples()]
        st.dataframe(pd.DataFrame({"Store ID": m.id, "Store": m["name"], "City": m.city,
                                   "Visit date": m.date.dt.strftime("%d-%b-%Y"), "Auditor": m.auditor,
                                   "Difference (m)": m.distance_m, "Google Maps": links}),
                     hide_index=True, width="stretch",
                     column_config={"Google Maps": st.column_config.LinkColumn(display_text="Open both points")})
with t1:
    if out.empty:
        st.success("No visit in this selection is beyond the limit.")
    for r in out.sort_values("distance_m", ascending=False).itertuples():
        st.error(f"**{r.id} · {r.name}** ({r.city}): {master_text(r)}; "
                 f"visit on {r.date:%d %b} by {r.auditor} at {r.lat:.6f}, {r.lon:.6f} "
                 f"was **{r.distance_m:,.0f} m** away.")
with t2:
    if len(later):
        a, b = st.columns(2)
        for col, key, title in ((a, "city", "City"), (b, "auditor", "Auditor")):
            g = later.groupby([key, "status"]).size().reset_index(name="visits")
            col.plotly_chart(px.bar(g, x=key, y="visits", color="status", title=f"Checked visits by {title}",
                                    color_discrete_map={"Within": GREEN, "Outside": RED}), width="stretch")
        st.dataframe(later.groupby("auditor").agg(checked_visits=("id", "size"),
                     outside=("status", lambda s: int((s == "Outside").sum())),
                     max_distance_m=("distance_m", "max")).reset_index(), hide_index=True, width="stretch")
    else:
        st.info("No visits to compare in this selection.")
with t3:
    sid = st.selectbox("Store (largest distance first)", list(summary["Store ID"]))
    s = v[v.id == sid]
    st.info(summary.loc[summary["Store ID"] == sid, "Summary"].iloc[0])
    pts = s.assign(label=s.date.dt.strftime("%d %b"))
    if not (s.status == "Master").any():
        master = pts.iloc[[0]].assign(label="Master location", status="Master", distance_m=0.0,
                                      auditor="-", lat=s.master_lat.iloc[0], lon=s.master_lon.iloc[0])
        pts = pd.concat([pts, master])
    fig = px.scatter_map(pts, lat="lat", lon="lon", color="status",
                         hover_name="label", hover_data=["auditor", "distance_m"], zoom=15, height=450,
                         color_discrete_map={"Master": BLUE, "Within": GREEN, "Outside": RED},
                         map_style="open-street-map")
    fig.update_traces(marker_size=15)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(nice(s), hide_index=True, width="stretch")
with t4:
    st.dataframe(summary, hide_index=True, width="stretch")
with t5:
    st.dataframe(nice(v), hide_index=True, width="stretch")

buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as w:
    weekly_table(rawf, target, today, df).query("`Present week`").drop(columns=["_start", "_end"]).to_excel(w, sheet_name="Weekly tracker", index=False)
    master_data(allv).to_excel(w, sheet_name="Master data", index=False)
    nice(out).to_excel(w, sheet_name="Outside limit", index=False)
    summary.to_excel(w, sheet_name="Store summary", index=False)
    nice(v).to_excel(w, sheet_name="All visits", index=False)
st.sidebar.download_button("⬇ Download Excel report", buf.getvalue(), "visit_location_report.xlsx")
