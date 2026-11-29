import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from io import BytesIO
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Nassau Candy | Project 02", page_icon="🍬", layout="wide", initial_sidebar_state="collapsed")

# ---------- THEME ----------
BG = "#F5F2EC"
INK = "#202725"
MUTED = "#68736D"
ORANGE = "#D96F3D"
DARK = "#202725"
GOLD = "#D7B36A"
GREEN = "#668675"
BORDER = "#E7E0D5"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#F5F2EC;color:#202725;}
[data-testid="stSidebar"] {display:none;}
[data-testid="stHeader"] {background:rgba(245,242,236,.96);}
.block-container {max-width:1500px;padding:1.5rem 3.2rem 3rem;}
.brand {
 display:flex;justify-content:space-between;align-items:center;gap:16px;
 background:#202725;color:#fff;border-radius:18px;padding:17px 23px;
 box-shadow:0 12px 28px rgba(32,39,37,.12);border:1px solid #3b4640;
}
.brand-main {font-family:Manrope,sans-serif;font-size:20px;font-weight:800;letter-spacing:.3px;color:#fff;}
.brand-sub {font-size:10px;font-weight:800;letter-spacing:2px;color:#F2A174;margin-top:2px;}
.brand-meta {font-size:11px;color:#D2D8D2;letter-spacing:.6px;text-align:right;}
.nav-label {font-size:10px;font-weight:800;letter-spacing:1.6px;color:#7D867F;margin:22px 0 8px;}
/* Navigation: strong contrast, no washed-out labels */
div[role="radiogroup"] {display:flex;flex-wrap:wrap;gap:8px;align-items:center;}
div[role="radiogroup"] label {
 background:#FFFFFF !important;border:1px solid #E3DCCF !important;border-radius:11px !important;
 padding:10px 15px !important;margin:0 !important;min-height:42px;
 box-shadow:0 2px 7px rgba(32,39,37,.035);
}
div[role="radiogroup"] label p, div[role="radiogroup"] label span,
div[role="radiogroup"] label div {color:#26312B !important;font-weight:700 !important;opacity:1 !important;}
div[role="radiogroup"] label[data-checked="true"] {
 background:#D96F3D !important;border-color:#D96F3D !important;
}
div[role="radiogroup"] label[data-checked="true"] p,
div[role="radiogroup"] label[data-checked="true"] span,
div[role="radiogroup"] label[data-checked="true"] div {color:#FFFFFF !important;}
div[role="radiogroup"] input {accent-color:#D96F3D !important;}
.hero {
 background:linear-gradient(112deg,#202725 0%,#303B34 68%,#465448 100%);
 border-radius:20px;padding:30px 34px;color:white;margin:19px 0 20px;
 box-shadow:0 12px 28px rgba(32,39,37,.10);border:1px solid #3A463E;
}
.hero-kicker {font-size:10px;letter-spacing:2px;font-weight:800;color:#F2A174;}
.hero-title {font-family:Manrope,sans-serif;font-size:31px;line-height:1.18;font-weight:800;color:#fff;margin:8px 0 7px;}
.hero-desc {font-size:13px;color:#D8DED8;max-width:780px;}
.filter-box {background:white;border:1px solid #E7E0D5;border-radius:14px;padding:10px 15px;margin:12px 0 18px;}
.section-title {font-family:Manrope,sans-serif;font-size:19px;font-weight:800;color:#202725;margin:23px 0 4px;}
.section-sub {font-size:12px;color:#758078;margin:0 0 12px;}
.kpi {
 background:#fff;border:1px solid #E8E1D6;border-radius:15px;padding:17px 18px;
 min-height:126px;box-shadow:0 6px 18px rgba(32,39,37,.045);border-top:3px solid #D96F3D;
}
.kpi-label {font-size:10px;letter-spacing:1px;font-weight:800;color:#778078;}
.kpi-value {font-family:Manrope,sans-serif;font-size:25px;font-weight:800;color:#202725;margin-top:12px;}
.kpi-note {font-size:10px;color:#929990;margin-top:3px;}
div[data-testid="stPlotlyChart"],div[data-testid="stDataFrame"] {
 background:#fff;border:1px solid #E9E2D8;border-radius:15px;padding:7px;
 box-shadow:0 5px 18px rgba(32,39,37,.035);
}
.stButton>button,.stDownloadButton>button {
 background:#D96F3D;color:#fff;border:0;border-radius:9px;font-weight:700;
}
.stButton>button:hover,.stDownloadButton>button:hover {background:#B9572E;color:#fff;border:0;}
[data-testid="stExpander"] {background:#fff;border:1px solid #E7E0D5;border-radius:13px;}
[data-testid="stMetric"] {background:#fff;border:1px solid #E7E0D5;border-radius:12px;padding:12px;}
.insight {background:#F8EADF;border-left:4px solid #D96F3D;border-radius:10px;padding:14px 17px;color:#5D4030;margin:13px 0;}
.warning {background:#FFF2D8;border-left:4px solid #D49A35;border-radius:10px;padding:14px 17px;color:#674D20;margin:13px 0;}
hr {border-color:#E5DED3;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ---------- DATA ----------
@st.cache_data
def load_data(file_bytes=None):
    if file_bytes is not None:
        raw = pd.read_csv(BytesIO(file_bytes))
    else:
        csv_files = list(Path(__file__).parent.glob("*.csv"))
        if not csv_files:
            return None
        raw = pd.read_csv(csv_files[0])
    raw.columns = raw.columns.str.strip()
    required = ["Order ID","Order Date","Ship Date","Product Name","Sales","Gross Profit","Units","Region"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError("CSV mein ye columns nahi mile: " + ", ".join(missing))
    raw["Order Date"] = pd.to_datetime(raw["Order Date"], dayfirst=True, errors="coerce")
    raw["Ship Date"] = pd.to_datetime(raw["Ship Date"], dayfirst=True, errors="coerce")
    for c in ["Sales","Gross Profit","Units","Cost"]:
        if c in raw.columns:
            raw[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0)
    raw["Shipping Lead Time"] = (raw["Ship Date"] - raw["Order Date"]).dt.days
    raw = raw.dropna(subset=["Shipping Lead Time"])
    return raw[raw["Shipping Lead Time"] >= 0].copy()

def fmt_money(x):
    return f"₹{x:,.0f}"

def hero(kicker, title, desc):
    st.markdown(f'<div class="hero"><div class="hero-kicker">{kicker}</div><div class="hero-title">{title}</div><div class="hero-desc">{desc}</div></div>',unsafe_allow_html=True)

def section(title, subtitle=""):
    st.markdown(f'<div class="section-title">{title}</div><div class="section-sub">{subtitle}</div>',unsafe_allow_html=True)

def kpi(label,value,note):
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',unsafe_allow_html=True)

def style_chart(fig, height=350):
    # Keep the chart title within Plotly's valid 0-to-1 vertical range.
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="DM Sans", color="#26312B", size=12),
        margin=dict(l=12, r=15, t=85, b=15),
        title=dict(
            font=dict(family="Manrope", size=16, color="#202725"),
            x=0.02,
            y=0.97,
            xanchor="left",
            yanchor="top",
        ),
        legend=dict(orientation="h", y=1.08, x=0),
        colorway=[ORANGE, DARK, GOLD, GREEN, "#E8A17B"],
    )
    fig.update_xaxes(showgrid=False,linecolor=BORDER,tickfont=dict(color="#566159"))
    fig.update_yaxes(showgrid=True,gridcolor="#EEEAE3",zeroline=False,tickfont=dict(color="#566159"))
    return fig

try:
    df=load_data()
except Exception as e:
    st.error(str(e))
    st.stop()

if df is None:
    uploaded=st.file_uploader("Upload Nassau Candy Project 2 CSV",type=["csv"])
    if uploaded is None:
        st.info("Apni Project 2 CSV file ko app.py ke same folder mein rakho, ya yahan upload karo.")
        st.stop()
    try:
        df=load_data(uploaded.getvalue())
    except Exception as e:
        st.error(str(e))
        st.stop()

# ---------- HEADER + NAV ----------
st.markdown("""
<div class="brand">
 <div><div class="brand-main">🍬 NASSAU CANDY</div><div class="brand-sub">SUPPLY CHAIN & BUSINESS INTELLIGENCE</div></div>
 <div class="brand-meta">PROJECT 02<br>DATA ANALYTICS • MACHINE LEARNING</div>
</div>
<div class="nav-label">YOUR WORKSPACE  /  SELECT A SECTION</div>
""",unsafe_allow_html=True)

pages=["Overview","Revenue & Profit","Region Analysis","Product Clusters","What-if Simulator","Recommendations"]
page=st.radio("Workspace navigation",pages,horizontal=True,label_visibility="collapsed")

# ---------- FILTERS ----------
with st.expander("⚙️  FILTER YOUR DATA  —  choose regions and products",expanded=False):
    all_regions=sorted(df["Region"].dropna().astype(str).unique())
    all_products=sorted(df["Product Name"].dropna().astype(str).unique())
    f1,f2=st.columns(2)
    with f1:
        chosen_regions=st.multiselect("Select regions",all_regions,default=all_regions)
    with f2:
        chosen_products=st.multiselect("Select products",all_products,default=all_products)
    st.caption(f"Dataset contains {len(df):,} valid records.")
if "chosen_regions" not in locals():
    chosen_regions=sorted(df["Region"].dropna().astype(str).unique())
    chosen_products=sorted(df["Product Name"].dropna().astype(str).unique())

data=df[df["Region"].astype(str).isin(chosen_regions)&df["Product Name"].astype(str).isin(chosen_products)].copy()
if data.empty:
    st.warning("No records found. Open filters and select at least one region and product.")
    st.stop()

order_count=data["Order ID"].nunique()
sales=data["Sales"].sum()
profit=data["Gross Profit"].sum()
avg_lead=data["Shipping Lead Time"].mean()
margin=(profit/sales*100) if sales else 0

# ---------- PAGES ----------
if page=="Overview":
    hero("PROJECT 02  /  EXECUTIVE OVERVIEW","Your supply chain, at a glance.","A clean overview of sales, profitability, order activity and shipping patterns from the Nassau Candy dataset.")
    cols=st.columns(4)
    cards=[("TOTAL ORDERS",f"{order_count:,}","Unique orders in selected data"),("TOTAL SALES",fmt_money(sales),"Recorded sales value"),("GROSS PROFIT",fmt_money(profit),"Recorded gross profit"),("AVG. SHIPPING LEAD",f"{avg_lead:,.1f} days","Calculated from source dates")]
    for c,item in zip(cols,cards):
        with c:kpi(*item)
    section("Business performance","See which regions contribute to sales and profit.")
    left,right=st.columns(2)
    region_data=data.groupby("Region",as_index=False).agg(Sales=("Sales","sum"),Profit=("Gross Profit","sum"))
    with left:
        fig=px.bar(region_data,x="Region",y="Sales",color="Region",title="Sales by region",text_auto=".2s")
        st.plotly_chart(style_chart(fig),use_container_width=True)
    with right:
        fig=px.pie(region_data,names="Region",values="Profit",hole=.62,title="Profit share by region",color_discrete_sequence=[ORANGE,DARK,GOLD,GREEN])
        fig.update_traces(textposition="inside",textinfo="percent+label")
        st.plotly_chart(style_chart(fig),use_container_width=True)
    trend=data.dropna(subset=["Order Date"]).copy()
    trend["Month"]=trend["Order Date"].dt.to_period("M").astype(str)
    trend=trend.groupby("Month",as_index=False)["Sales"].sum()
    if not trend.empty:
        fig=px.area(trend,x="Month",y="Sales",title="Monthly sales trend")
        fig.update_traces(line_color=ORANGE,fillcolor="rgba(217,111,61,.16)")
        st.plotly_chart(style_chart(fig,330),use_container_width=True)
    section("Machine learning model comparison","Previously calculated in your project notebook.")
    benchmark=pd.DataFrame({"Model":["Random Forest","Gradient Boosting","Linear Regression"],"MAE":[120.66,157.93,181.24],"RMSE":[144.16,167.69,182.24],"R²":[0.7061,0.6024,0.5304]})
    st.dataframe(benchmark,use_container_width=True,hide_index=True)
    st.caption("Model metrics are carried over from the notebook; this dashboard does not retrain the models.")

elif page=="Revenue & Profit":
    hero("COMMERCIAL PERFORMANCE","Revenue & profit dashboard","Explore product-level sales, profit contribution and the relationship between revenue and profitability.")
    cols=st.columns(3)
    for c,item in zip(cols,[("TOTAL SALES",fmt_money(sales),"All selected products"),("GROSS PROFIT",fmt_money(profit),"Recorded gross profit"),("PROFIT MARGIN",f"{margin:.2f}%","Gross profit ÷ sales")]):
        with c:kpi(*item)
    products_data=data.groupby("Product Name",as_index=False).agg(Sales=("Sales","sum"),Profit=("Gross Profit","sum"),Units=("Units","sum")).sort_values("Sales",ascending=False)
    a,b=st.columns(2)
    with a:
        fig=px.bar(products_data.head(10).sort_values("Sales"),x="Sales",y="Product Name",orientation="h",title="Top 10 products by sales",color="Sales",color_continuous_scale=["#F8EADF",ORANGE,DARK])
        st.plotly_chart(style_chart(fig,430),use_container_width=True)
    with b:
        fig=px.scatter(products_data,x="Sales",y="Profit",size="Units",hover_name="Product Name",title="Sales vs. gross profit",color="Profit",color_continuous_scale=["#F8EADF",ORANGE,DARK])
        st.plotly_chart(style_chart(fig,430),use_container_width=True)
    section("Product performance table","Detailed product-level business metrics.")
    st.dataframe(products_data.style.format({"Sales":"₹{:,.2f}","Profit":"₹{:,.2f}","Units":"{:,.0f}"}),use_container_width=True,hide_index=True)
    st.download_button("Download product performance CSV",products_data.to_csv(index=False).encode("utf-8"),"product_performance.csv","text/csv")

elif page=="Region Analysis":
    hero("REGIONAL INTELLIGENCE","Compare regions. Find the patterns.","Review sales, order volume and average shipping lead time by region.")
    rd=data.groupby("Region",as_index=False).agg(Sales=("Sales","sum"),Profit=("Gross Profit","sum"),Average_Lead_Time=("Shipping Lead Time","mean"),Orders=("Order ID","nunique"))
    cols=st.columns(3)
    for c,item in zip(cols,[("REGIONS",f"{len(rd)}","Regions in current selection"),("TOP SALES REGION",str(rd.loc[rd.Sales.idxmax(),"Region"]),"Highest recorded sales"),("HIGHEST AVG LEAD",f"{rd.Average_Lead_Time.max():,.1f} days","Among selected regions")]):
        with c:kpi(*item)
    a,b=st.columns(2)
    with a:
        fig=px.bar(rd,x="Region",y="Sales",color="Region",title="Sales by region",text_auto=".2s")
        st.plotly_chart(style_chart(fig),use_container_width=True)
    with b:
        fig=px.bar(rd,x="Region",y="Average_Lead_Time",color="Average_Lead_Time",title="Average shipping lead time",color_continuous_scale=["#F8EADF",ORANGE,DARK])
        st.plotly_chart(style_chart(fig),use_container_width=True)
    combos=data.groupby(["Region","Product Name"],as_index=False).agg(Average_Lead_Time=("Shipping Lead Time","mean"),Total_Orders=("Order ID","nunique"),Total_Sales=("Sales","sum"),Total_Profit=("Gross Profit","sum"))
    section("Region × product analysis","Combinations with the longest calculated shipping lead time.")
    st.dataframe(combos.sort_values("Average_Lead_Time",ascending=False).head(20),use_container_width=True,hide_index=True)
    st.download_button("Download region analysis CSV",combos.to_csv(index=False).encode("utf-8"),"region_product_analysis.csv","text/csv")
    st.markdown('<div class="warning"><b>Data quality note:</b> The source dates produce unusually long lead-time values. Verify Order Date and Ship Date in the original dataset before interpreting them as actual transit times.</div>',unsafe_allow_html=True)

elif page=="Product Clusters":
    hero("PRODUCT SEGMENTATION","Understand product behaviour.","K-Means groups products using sales, gross profit, units and average shipping lead time.")
    p=data.groupby("Product Name",as_index=False).agg(Sales=("Sales","sum"),Profit=("Gross Profit","sum"),Units=("Units","sum"),Average_Lead_Time=("Shipping Lead Time","mean"))
    if len(p)<3:
        st.warning("Select at least three products in the filters to create clusters.")
    else:
        features=StandardScaler().fit_transform(p[["Sales","Profit","Units","Average_Lead_Time"]].fillna(0))
        p["Cluster"]=KMeans(n_clusters=3,random_state=42,n_init=10).fit_predict(features).astype(str)
        fig=px.scatter(p,x="Sales",y="Average_Lead_Time",size="Units",color="Cluster",hover_name="Product Name",title="Product clusters | sales vs. average lead time",color_discrete_map={"0":ORANGE,"1":DARK,"2":GOLD})
        fig.update_traces(marker=dict(line=dict(width=1,color="white"),opacity=.9))
        st.plotly_chart(style_chart(fig,440),use_container_width=True)
        summary=p.groupby("Cluster",as_index=False).agg(Products=("Product Name","count"),Average_Sales=("Sales","mean"),Average_Profit=("Profit","mean"),Average_Lead_Time=("Average_Lead_Time","mean"))
        section("Cluster summary","Compare the average profile of each group.")
        st.dataframe(summary,use_container_width=True,hide_index=True)
        section("Products in each cluster")
        st.dataframe(p.sort_values(["Cluster","Sales"],ascending=[True,False]),use_container_width=True,hide_index=True)
        st.caption("Cluster labels 0, 1 and 2 are identifiers only; they do not represent rank.")

elif page=="What-if Simulator":
    hero("SCENARIO LAB","What if shipping improved?","Change the assumed improvement percentage and compare the current average with a hypothetical scenario.")
    improvement=st.slider("Assumed lead-time improvement",5,30,20,5,format="%d%%")
    new_lead=avg_lead*(1-improvement/100)
    cols=st.columns(3)
    for c,item in zip(cols,[("CURRENT AVG. LEAD",f"{avg_lead:,.1f} days","Calculated from source dates"),("SCENARIO AVG. LEAD",f"{new_lead:,.1f} days",f"Assuming {improvement}% improvement"),("HYPOTHETICAL DIFFERENCE",f"{avg_lead-new_lead:,.1f} days","Difference per order average")]):
        with c:kpi(*item)
    comp=pd.DataFrame({"Scenario":["Current average","Hypothetical scenario"],"Average lead time":[avg_lead,new_lead]})
    fig=px.bar(comp,x="Scenario",y="Average lead time",color="Scenario",text_auto=".1f",title="Current vs. hypothetical average lead time",color_discrete_sequence=[DARK,ORANGE])
    st.plotly_chart(style_chart(fig,330),use_container_width=True)
    sc=data.groupby(["Region","Product Name"],as_index=False).agg(Average_Lead_Time=("Shipping Lead Time","mean"),Orders=("Order ID","nunique"),Sales=("Sales","sum"),Profit=("Gross Profit","sum"))
    sc["Scenario_Lead_Time"]=sc["Average_Lead_Time"]*(1-improvement/100)
    sc["Hypothetical_Days_Saved_Per_Order"]=sc["Average_Lead_Time"]-sc["Scenario_Lead_Time"]
    section("Scenario by region and product")
    st.dataframe(sc.sort_values("Hypothetical_Days_Saved_Per_Order",ascending=False),use_container_width=True,hide_index=True)
    st.markdown(f'<div class="warning"><b>Important:</b> This is only a mathematical what-if scenario using an assumed {improvement}% reduction. It is not an actual or guaranteed operational improvement, factory saving or cost saving.</div>',unsafe_allow_html=True)
    st.download_button("Download scenario results CSV",sc.to_csv(index=False).encode("utf-8"),"what_if_scenario.csv","text/csv")

elif page=="Recommendations":
    hero("ACTION PRIORITIES","Focus on the combinations that matter.","A screening list based on order volume and calculated lead time, to guide further investigation.")
    rec=data.groupby(["Region","Product Name"],as_index=False).agg(Average_Lead_Time=("Shipping Lead Time","mean"),Total_Orders=("Order ID","nunique"),Total_Sales=("Sales","sum"),Total_Profit=("Gross Profit","sum"))
    rec["Potential_Days_Saved_Per_Order"]=rec["Average_Lead_Time"]*.20
    rec["Priority_Score"]=rec["Potential_Days_Saved_Per_Order"]*rec["Total_Orders"]
    rec["Priority"]=np.where(rec["Total_Orders"]>=50,"High Priority","Review")
    rec=rec.sort_values("Priority_Score",ascending=False)
    cols=st.columns(3)
    for c,item in zip(cols,[("HIGH-PRIORITY COMBOS",f"{(rec.Priority=='High Priority').sum()}","At least 50 unique orders"),("COMBINATIONS REVIEWED",f"{len(rec)}","Region and product pairs"),("SCENARIO ASSUMPTION","20%","Used only for ranking")]):
        with c:kpi(*item)
    section("Top 15 combinations to investigate","Priority score = hypothetical 20% days saved per order × unique orders.")
    top=rec.head(15)
    st.dataframe(top,use_container_width=True,hide_index=True)
    fig=px.bar(top.sort_values("Priority_Score"),x="Priority_Score",y="Product Name",color="Region",orientation="h",title="Priority score by product and region",color_discrete_sequence=[ORANGE,DARK,GOLD,GREEN])
    st.plotly_chart(style_chart(fig,450),use_container_width=True)
    st.markdown('<div class="insight"><b>Recommended next steps</b><br>1. Validate the original order and shipping dates.<br>2. Investigate high-volume product-region combinations first.<br>3. Review factory, inventory and route details when available.<br>4. Recalculate priorities with verified operational data.</div>',unsafe_allow_html=True)
    st.download_button("Download recommendation register CSV",rec.to_csv(index=False).encode("utf-8"),"recommendation_register.csv","text/csv")

st.markdown("---")
st.markdown('<div style="text-align:center;color:#879088;font-size:10px;letter-spacing:1px;line-height:1.8;">NASSAU CANDY  •  PROJECT 02  •  OPERATIONS INTELLIGENCE<br>PYTHON  |  STREAMLIT  |  PLOTLY  |  SCIKIT-LEARN</div>',unsafe_allow_html=True)
