import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Demand & Production Planning Intelligence", page_icon="🏭", layout="wide")
st.markdown("""<style>.main-title{font-size:2.1rem;font-weight:800}.sub-title{color:#64748b;margin-top:-.5rem}div[data-testid="stMetric"]{background:rgba(100,116,139,.07);padding:13px;border-radius:12px}</style>""", unsafe_allow_html=True)

PRODUCTS=["P-100","P-200","P-300","P-400","P-500"]
BASE={"P-100":850,"P-200":540,"P-300":1120,"P-400":680,"P-500":390}
PRICE={"P-100":1250,"P-200":2450,"P-300":780,"P-400":1680,"P-500":3250}
COST={"P-100":710,"P-200":1510,"P-300":460,"P-400":990,"P-500":2180}
CAP={"P-100":1050,"P-200":720,"P-300":1450,"P-400":850,"P-500":520}
LEAD={"P-100":1,"P-200":2,"P-300":1,"P-400":2,"P-500":3}
WORKERS={"P-100":18,"P-200":22,"P-300":20,"P-400":16,"P-500":24}
REQUIRED=["Month","Product ID","Actual Demand","Selling Price","Production Cost","Production Capacity","Inventory","Lead Time","Workforce"]

@st.cache_data
def generate_data(months=36, seed=42, nprod=5):
    rng=np.random.default_rng(seed)
    dates=pd.date_range(end=pd.Timestamp.today().normalize().replace(day=1)-pd.offsets.MonthBegin(1),periods=months,freq="MS")
    rows=[]
    for p in PRODUCTS[:nprod]:
        level=BASE[p]; trend=rng.uniform(-.006,.018); phase=rng.uniform(0,2*np.pi); stock=int(level*rng.uniform(.25,.55))
        for t,m in enumerate(dates):
            seasonal=1+.17*np.sin(2*np.pi*(m.month-1)/12+phase)+.06*np.cos(4*np.pi*(m.month-1)/12+phase/2)
            shock=rng.choice([rng.uniform(.68,.84),rng.uniform(1.18,1.42)]) if rng.random()<.075 else 1
            demand=max(20,int(level*seasonal*(1+trend*t)*shock+rng.normal(0,level*.075)))
            capacity=int(CAP[p]*rng.uniform(.88,1.05)); opening=stock
            production=min(capacity,max(0,int(demand*rng.uniform(.92,1.08))))
            stock=max(0,stock+production-demand)
            rows.append([m,p,demand,PRICE[p],COST[p],capacity,opening,LEAD[p],WORKERS[p]])
    return pd.DataFrame(rows,columns=REQUIRED)

def ma(y,w): return float(np.mean(np.asarray(y)[-min(w,len(y)):]))
def wma(y,w):
    a=np.asarray(y,dtype=float)[-min(w,len(y)):]; return float(np.average(a,weights=np.arange(1,len(a)+1)))
def ses(y,alpha):
    level=float(y[0])
    for v in y[1:]: level=alpha*float(v)+(1-alpha)*level
    return level
def predict(y,method,h,w,alpha):
    y=np.asarray(y,dtype=float)
    if method=="Moving average": return np.repeat(ma(y,w),h)
    if method=="Weighted moving average": return np.repeat(wma(y,w),h)
    if method=="Exponential smoothing": return np.repeat(ses(y,alpha),h)
    if method=="Trend-based":
        if len(y)<2: return np.repeat(y[-1],h)
        slope,intercept=np.polyfit(np.arange(len(y)),y,1)
        return np.maximum(0,intercept+slope*np.arange(len(y),len(y)+h))
    return np.array([y[-12+i%12] if len(y)>=12 else y[-1] for i in range(h)])
METHODS=["Moving average","Weighted moving average","Exponential smoothing","Trend-based","Seasonal naive"]
def scores(y,n,w,a):
    y=np.asarray(y,dtype=float)
    if len(y)<=n+2: return pd.DataFrame()
    train,actual=y[:-n],y[-n:]; rows=[]
    for method in METHODS:
        pred=predict(train,method,n,w,a); err=actual-pred
        mape=np.mean(np.abs(err[actual!=0]/actual[actual!=0]))*100 if np.any(actual!=0) else np.nan
        rows.append({"Method":method,"MAE":np.mean(np.abs(err)),"RMSE":np.sqrt(np.mean(err**2)),"MAPE (%)":mape})
    return pd.DataFrame(rows).sort_values("RMSE")

st.markdown('<div class="main-title">🏭 Demand Forecasting & Production Planning Intelligence</div>',unsafe_allow_html=True)
st.markdown('<div class="sub-title">Demand signals • Forecast accuracy • Inventory policy • Capacity feasibility • Production scenarios</div>',unsafe_allow_html=True)
with st.sidebar:
    st.header("Data and model settings")
    months=st.slider("Synthetic history (months)",24,36,36); nprod=st.slider("Products",3,5,5)
    seed=st.number_input("Random seed",1,999999,42)
    upload=st.file_uploader("Upload historical demand CSV",type=["csv"])
    st.divider()
    horizon=st.slider("Forecast horizon (months)",3,12,6)
    holdout=st.slider("Holdout months",3,6,4)
    method=st.selectbox("Forecast method for plan",METHODS)
    window=st.slider("Moving average window",2,12,3)
    alpha=st.slider("Smoothing alpha",.05,.95,.35,.05)
    seasonal=st.checkbox("Apply recent seasonal profile",True)
    st.divider()
    safety=st.slider("Safety stock (% of average forecast)",0,60,15,5)
    cap_change=st.slider("Capacity adjustment (%)",-30,40,0,5)
    inv_change=st.slider("Opening inventory adjustment (%)",-50,100,0,5)
    productivity=st.slider("Workforce productivity change (%)",-20,30,0,5)

df=generate_data(months,int(seed),nprod)
if upload:
    try:
        raw=pd.read_csv(upload); missing=[c for c in REQUIRED if c not in raw]
        if missing: st.sidebar.error("Missing columns: "+", ".join(missing))
        else:
            raw["Month"]=pd.to_datetime(raw["Month"],errors="coerce")
            for c in REQUIRED[2:]: raw[c]=pd.to_numeric(raw[c],errors="coerce")
            df=raw.dropna(subset=REQUIRED).copy()
            df["Month"]=df["Month"].dt.to_period("M").dt.to_timestamp()
    except Exception as e: st.sidebar.error(f"CSV error: {e}")
df=df.dropna(subset=REQUIRED).copy()
for c in ["Actual Demand","Production Capacity","Inventory","Lead Time","Workforce"]: df[c]=pd.to_numeric(df[c],errors="coerce").clip(lower=0)
for c in ["Selling Price","Production Cost"]: df[c]=pd.to_numeric(df[c],errors="coerce")
df=df.dropna(subset=REQUIRED).sort_values(["Product ID","Month"])
if df.duplicated(["Product ID","Month"]).any():
    st.warning("Duplicate product-month records aggregated.")
    df=df.groupby(["Month","Product ID"],as_index=False).agg({"Actual Demand":"sum","Selling Price":"first","Production Cost":"first","Production Capacity":"mean","Inventory":"first","Lead Time":"first","Workforce":"first"})
products=sorted(df["Product ID"].astype(str).unique())
selected=st.sidebar.multiselect("Products",products,default=products)
if not selected: st.warning("Select at least one product."); st.stop()
df=df[df["Product ID"].isin(selected)].copy()
if df.empty: st.stop()

future=pd.date_range(df.Month.max()+pd.offsets.MonthBegin(1),periods=horizon,freq="MS")
frows=[]
for p in selected:
    h=df[df["Product ID"]==p].sort_values("Month"); y=h["Actual Demand"].to_numpy()
    f=predict(y,method,horizon,window,alpha)
    if seasonal and len(y)>=12:
        prof=np.array([np.mean([y[k] for k in range(len(y)) if k%12==m]) for m in range(12)])
        prof=prof/max(prof.mean(),1e-9); f=f*np.array([prof[m.month-1] for m in future])
    f=np.maximum(0,np.round(f)).astype(int)
    for m,v in zip(future,f): frows.append({"Month":m,"Product ID":p,"Forecast Demand":int(v)})
forecast=pd.DataFrame(frows)

plan=forecast.merge(df.groupby("Product ID",as_index=False).agg(Unit_Price=("Selling Price","last"),Unit_Cost=("Production Cost","last"),Base_Capacity=("Production Capacity","mean"),Initial_Inventory=("Inventory","last"),Lead_Time=("Lead Time","last"),Workforce=("Workforce","last")),on="Product ID")
plan["Adjusted Capacity"]=(plan.Base_Capacity*(1+cap_change/100)*(1+productivity/100)).round().clip(lower=0)
plan["Opening Inventory"]=(plan.Initial_Inventory*(1+inv_change/100)).round().clip(lower=0)
plan["Target Safety Stock"]=(plan.groupby("Product ID")["Forecast Demand"].transform("mean")*safety/100).round()
plan["Required Production"]=(plan["Forecast Demand"]+plan["Target Safety Stock"]-plan["Opening Inventory"]).clip(lower=0).round()
plan["Planned Production"]=np.minimum(plan["Required Production"],plan["Adjusted Capacity"]).round()
plan["Projected Ending Inventory"]=plan["Opening Inventory"]+plan["Planned Production"]-plan["Forecast Demand"]
plan["Unmet Demand / Shortfall"]=(-plan["Projected Ending Inventory"]).clip(lower=0)
plan["Capacity Utilization (%)"]=np.where(plan["Adjusted Capacity"]>0,plan["Planned Production"]/plan["Adjusted Capacity"]*100,0)
plan["Production Cost (₹)"]=plan["Planned Production"]*plan["Unit_Cost"]

tab=st.tabs(["Executive dashboard","Demand history","Forecast workbench","Production plan","Inventory & capacity","Scenario lab","GenAI advice","Data explorer","Metric guide"])
short=float(plan["Unmet Demand / Shortfall"].sum()); avgutil=float(plan["Capacity Utilization (%)"].mean())
with tab[0]:
    st.subheader("Management overview")
    a,b,c,d,e=st.columns(5)
    a.metric("Historical demand",f"{df['Actual Demand'].sum():,.0f}")
    b.metric("Forecast demand",f"{forecast['Forecast Demand'].sum():,.0f}")
    c.metric("Planned production",f"{plan['Planned Production'].sum():,.0f}")
    d.metric("Projected shortfall",f"{short:,.0f}")
    e.metric("Avg capacity utilization",f"{avgutil:.1f}%")
    x,y=st.columns(2)
    with x: st.plotly_chart(px.area(df.groupby("Month",as_index=False)["Actual Demand"].sum(),x="Month",y="Actual Demand",title="Aggregate historical demand"),use_container_width=True)
    with y: st.plotly_chart(px.pie(df.groupby("Product ID",as_index=False)["Actual Demand"].sum(),names="Product ID",values="Actual Demand",hole=.45,title="Historical demand mix"),use_container_width=True)
    z,w=st.columns(2)
    with z: st.plotly_chart(px.bar(forecast.groupby("Month",as_index=False)["Forecast Demand"].sum(),x="Month",y="Forecast Demand",title="Monthly forecast"),use_container_width=True)
    with w:
        mix=plan.groupby("Product ID",as_index=False).agg(Forecast=("Forecast Demand","sum"),Production=("Planned Production","sum"))
        st.plotly_chart(px.bar(mix.melt("Product ID",var_name="Measure",value_name="Units"),x="Product ID",y="Units",color="Measure",barmode="group",title="Forecast vs planned production"),use_container_width=True)
    if short: st.warning(f"Plan shows {short:,.0f} units of inventory/capacity shortfall.")
    else: st.success("Selected plan covers forecast demand in the simplified monthly balance.")

with tab[1]:
    st.subheader("Historical demand patterns")
    a,b=st.columns(2)
    with a: st.plotly_chart(px.line(df,x="Month",y="Actual Demand",color="Product ID",markers=True,title="Demand history by product"),use_container_width=True)
    with b: st.plotly_chart(px.box(df,x="Product ID",y="Actual Demand",color="Product ID",title="Demand variability"),use_container_width=True)
    c,d=st.columns(2)
    with c:
        seasonality=df.assign(MonthNo=df.Month.dt.month).groupby(["MonthNo"],as_index=False)["Actual Demand"].mean()
        st.plotly_chart(px.line(seasonality,x="MonthNo",y="Actual Demand",markers=True,title="Average month-of-year seasonality"),use_container_width=True)
    with d:
        heat=df.pivot_table(index="Product ID",columns="Month",values="Actual Demand")
        st.plotly_chart(px.imshow(heat,aspect="auto",color_continuous_scale="Blues",title="Product-month demand heatmap"),use_container_width=True)
    stats=df.groupby("Product ID")["Actual Demand"].agg(["mean","median","std","min","max","sum"]).reset_index()
    stats["Coefficient of Variation (%)"]=stats["std"]/stats["mean"]*100
    st.dataframe(stats.round(2),use_container_width=True,hide_index=True)

with tab[2]:
    st.subheader("Forecasting methods and accuracy")
    score_rows=[]
    for p in selected:
        h=df[df["Product ID"]==p].sort_values("Month")
        sc=scores(h["Actual Demand"],holdout,window,alpha)
        if not sc.empty:
            best=sc.iloc[0]; score_rows.append({"Product ID":p,"Best model":best.Method,"MAE":best.MAE,"RMSE":best.RMSE,"MAPE (%)":best["MAPE (%)"]})
    st.dataframe(pd.DataFrame(score_rows).round(2),use_container_width=True,hide_index=True)
    p=selected[0]; h=df[df["Product ID"]==p].sort_values("Month"); sc=scores(h["Actual Demand"],holdout,window,alpha)
    x,y=st.columns(2)
    with x:
        if not sc.empty: st.plotly_chart(px.bar(sc,x="Method",y="RMSE",color="Method",title=f"RMSE comparison — {p}"),use_container_width=True)
    with y:
        if not sc.empty: st.plotly_chart(px.bar(sc,x="Method",y="MAE",color="Method",title=f"MAE comparison — {p}"),use_container_width=True)
    fig=go.Figure()
    fig.add_scatter(x=h.Month,y=h["Actual Demand"],name="Actual",mode="lines+markers")
    ff=forecast[forecast["Product ID"]==p]
    fig.add_scatter(x=ff.Month,y=ff["Forecast Demand"],name=f"Forecast: {method}",mode="lines+markers",line=dict(dash="dash"))
    fig.update_layout(title=f"Actual and forecast demand — {p}",xaxis_title="Month",yaxis_title="Units")
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Holdout is chronological (latest months). MAE/RMSE are in units. MAPE can be unstable when actual demand is zero or close to zero.")

with tab[3]:
    st.subheader("Monthly production plan")
    cols=["Month","Product ID","Forecast Demand","Opening Inventory","Target Safety Stock","Required Production","Adjusted Capacity","Planned Production","Projected Ending Inventory","Unmet Demand / Shortfall","Capacity Utilization (%)","Production Cost (₹)"]
    st.dataframe(plan[cols].round(1),use_container_width=True,hide_index=True,height=460)
    a,b=st.columns(2)
    with a: st.plotly_chart(px.bar(plan,x="Month",y="Planned Production",color="Product ID",title="Planned production by month"),use_container_width=True)
    with b: st.plotly_chart(px.bar(plan,x="Month",y="Forecast Demand",color="Product ID",title="Forecast demand by month"),use_container_width=True)
    c,d=st.columns(2)
    with c: st.plotly_chart(px.line(plan,x="Month",y="Projected Ending Inventory",color="Product ID",markers=True,title="Projected ending inventory"),use_container_width=True)
    with d: st.plotly_chart(px.bar(plan,x="Month",y="Capacity Utilization (%)",color="Product ID",title="Capacity utilization"),use_container_width=True)
    st.download_button("Download production plan CSV",plan.to_csv(index=False).encode(),"monthly_production_plan.csv","text/csv")

with tab[4]:
    st.subheader("Inventory, capacity and workforce analysis")
    a,b=st.columns(2)
    with a: st.plotly_chart(px.scatter(plan,x="Forecast Demand",y="Adjusted Capacity",color="Product ID",size="Planned Production",hover_data=["Month","Projected Ending Inventory"],title="Forecast demand vs capacity"),use_container_width=True)
    with b:
        cap=plan.groupby("Product ID",as_index=False).agg(Utilization=("Capacity Utilization (%)","mean"))
        st.plotly_chart(px.bar(cap,x="Product ID",y="Utilization",color="Product ID",title="Average capacity utilization"),use_container_width=True)
    c,d=st.columns(2)
    with c: st.plotly_chart(px.bar(plan,x="Month",y="Unmet Demand / Shortfall",color="Product ID",title="Monthly shortfall"),use_container_width=True)
    with d:
        wf=plan.groupby("Product ID",as_index=False).agg(Workforce=("Workforce","last"),Capacity=("Adjusted Capacity","mean"),Lead_Time=("Lead_Time","last"))
        st.plotly_chart(px.scatter(wf,x="Workforce",y="Capacity",size="Lead_Time",color="Product ID",title="Workforce vs capacity (bubble = lead time)"),use_container_width=True)
    summary=plan.groupby("Product ID",as_index=False).agg(Forecast=("Forecast Demand","sum"),Production=("Planned Production","sum"),Shortfall=("Unmet Demand / Shortfall","sum"),Avg_Utilization=("Capacity Utilization (%)","mean"),Ending_Inventory=("Projected Ending Inventory","last"),Workforce=("Workforce","last"),Lead_Time=("Lead_Time","last"))
    st.dataframe(summary.round(2),use_container_width=True,hide_index=True)

with tab[5]:
    st.subheader("What-if production scenario")
    totals=pd.DataFrame({"Measure":["Forecast demand","Planned production","Adjusted capacity"],"Units":[forecast["Forecast Demand"].sum(),plan["Planned Production"].sum(),plan["Adjusted Capacity"].sum()]})
    a,b,c,d=st.columns(4)
    a.metric("Forecast demand",f"{forecast['Forecast Demand'].sum():,.0f}")
    b.metric("Planned production",f"{plan['Planned Production'].sum():,.0f}")
    c.metric("Production cost",f"₹{plan['Production Cost (₹)'].sum():,.0f}")
    d.metric("Shortfall",f"{short:,.0f}")
    st.plotly_chart(px.bar(totals,x="Measure",y="Units",color="Measure",title="Demand, production and available capacity"),use_container_width=True)
    if short: st.error("Plan is not fully feasible under these assumptions. Consider overtime, subcontracting, inventory transfers, earlier production or demand prioritization.")
    else: st.success("Current plan covers forecast demand in the simplified monthly balance.")
    st.info("Lead time is shown as a planning attribute but is not used to offset order-release dates. This is a what-if planning model, not a finite-capacity optimizer.")

with tab[6]:
    st.subheader("GenAI-assisted forecast explanation and production advice")
    summary={"method":method,"horizon_months":horizon,"products":selected,"forecast_units":forecast.groupby("Product ID")["Forecast Demand"].sum().to_dict(),"shortfall_units":int(short),"average_capacity_utilization_pct":round(avgutil,1),"safety_stock_pct":safety,"capacity_change_pct":cap_change,"workforce_productivity_change_pct":productivity}
    def advice():
        out=[]
        if short>0: out.append("Capacity and inventory do not cover all forecast demand. Assess overtime, subcontracting, alternate shifts, inventory reallocation and customer prioritization for the affected product-months.")
        else: out.append("The current plan covers forecast demand under the selected assumptions. Monitor actual demand and avoid treating the plan as a guarantee.")
        if avgutil>90: out.append("Utilization is high. Protect critical products with capacity buffers, preventive maintenance and contingency supply.")
        elif avgutil<60: out.append("Utilization is low. Review batch sizes, campaign scheduling and labour allocation while controlling inventory exposure.")
        out += [f"Selected method: {method}. Compare product-level holdout MAE, RMSE and MAPE before adopting a single forecasting approach.",
                "Set safety stock by product using demand variability, service targets and replenishment lead time rather than relying permanently on one blanket percentage.",
                "Run a monthly S&OP review to reconcile sales assumptions, forecast changes, inventory, capacity, workforce and material availability."]
        return out
    if st.button("Generate production recommendations",type="primary"):
        recs=advice(); key=os.getenv("OPENAI_API_KEY")
        if key:
            try:
                from openai import OpenAI
                client=OpenAI(api_key=key)
                prompt="Act as a manufacturing planning consultant. Give five prioritized recommendations based only on this evidence. Include evidence, action, owner role, KPI, horizon and assumptions. Do not invent facts: "+str(summary)
                response=client.chat.completions.create(model=os.getenv("OPENAI_MODEL","gpt-4o-mini"),messages=[{"role":"user","content":prompt}],temperature=.25)
                st.markdown(response.choices[0].message.content)
            except Exception as ex:
                st.warning(f"GenAI unavailable; using rule-based fallback. {ex}")
                for i,r in enumerate(recs,1): st.markdown(f"{i}. {r}")
        else:
            st.info("OPENAI_API_KEY is not configured. Showing rule-based recommendations.")
            for i,r in enumerate(recs,1): st.markdown(f"{i}. {r}")
    with st.expander("View recommendation context"): st.json(summary)

with tab[7]:
    st.subheader("Historical data explorer")
    search=st.text_input("Search Product ID")
    view=df[df["Product ID"].str.contains(search,case=False,na=False)] if search else df
    st.dataframe(view,use_container_width=True,hide_index=True,height=420)
    st.download_button("Download historical CSV",view.to_csv(index=False).encode(),"historical_demand.csv","text/csv")
    st.markdown("**Forecast output**"); st.dataframe(forecast,use_container_width=True,hide_index=True)
with tab[8]:
    st.subheader("Definitions and assumptions")
    defs={
    "Moving average":"Mean of the most recent N observations; transparent but may lag trend.",
    "Weighted moving average":"Recent observations receive linearly increasing weights.",
    "Exponential smoothing":"Recursive level estimate controlled by alpha; higher alpha reacts faster.",
    "Trend-based":"Linear regression on time extrapolated into the future; vulnerable to trend changes.",
    "Seasonal naive":"Uses the corresponding month one year earlier where history allows.",
    "MAE":"Mean absolute forecast error in demand units.",
    "RMSE":"Root mean squared error in units; penalizes large misses.",
    "MAPE":"Percentage error; undefined or unstable for zero or near-zero actual demand.",
    "Production requirement":"max(0, forecast demand + target safety stock − opening inventory).",
    "Production quantity":"Minimum of required production and adjusted monthly capacity.",
    "Ending inventory":"Opening inventory + planned production − forecast demand.",
    "Capacity utilization":"Planned production divided by adjusted monthly capacity."}
    for k,v in defs.items():
        with st.expander(k): st.write(v)
    st.warning("Educational prototype: no bill of materials, raw-material constraints, work-centre routings, setup times, lot sizing, shift calendars, overtime rules, or detailed lead-time-offset order release. Safety stock is a simple percentage assumption, not a statistically optimized service-level policy.")
st.sidebar.divider()
st.sidebar.caption("Demand & Production Planning Intelligence · Educational prototype")
