from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency
import streamlit as st
import plotly.express as px
st.set_page_config(page_title='Customer retention analysis',layout='wide')
@st.cache_data
def load():
    d=pd.read_csv(Path(__file__).with_name('389_data.csv'))
    d['Age group']=pd.cut(d.age,[17,29,39,49,59,70],labels=['18–29','30–39','40–49','50–59','60–70'])
    d['Viewing group']=pd.cut(d.watch_hours,[-0.01,5,10,20,np.inf],labels=['0–5','>5–10','>10–20','>20'])
    d['Inactivity group']=pd.cut(d.last_login_days,[-1,10,20,30,40,50,60],labels=['0–10','11–20','21–30','31–40','41–50','51–60'])
    d['Fee associated with churn']=d.monthly_fee*d.churned
    return d

def summary(d,g):
    a=d.groupby(g,observed=True).agg(accounts=('churned','size'),canceled=('churned','sum'),fee=('Fee associated with churn','sum')).reset_index()
    p=a.canceled/a.accounts; n=a.accounts; z=1.96
    center=(p+z*z/(2*n))/(1+z*z/n); half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    a['rate']=100*p; a['lower']=100*(center-half); a['upper']=100*(center+half)
    return a

def associations(d):
    rows=[]
    for g in ['Viewing group','Inactivity group','subscription_type','Age group','payment_method','number_of_profiles']:
        t=pd.crosstab(d[g],d.churned)
        if min(t.shape)<2: continue
        chi,p,_,expected=chi2_contingency(t,correction=False)
        rows.append({'Factor':g,'Cramér V':np.sqrt(chi/(t.values.sum()*min(t.shape[0]-1,t.shape[1]-1))),'p-value':p,'Minimum expected count':expected.min()})
    return pd.DataFrame(rows,columns=['Factor','Cramér V','p-value','Minimum expected count']).sort_values('Cramér V',ascending=False)

def checks(d):
    return {'Missing original cells':int(d.iloc[:,:14].isna().sum().sum()),'Duplicate original rows':int(d.iloc[:,:14].duplicated().sum()),'Duplicate IDs':int(d.customer_id.duplicated().sum()),'Invalid age (18–70)':int((~d.age.between(18,70)).sum()),'Invalid monthly hours (0–744)':int((~d.watch_hours.between(0,744)).sum()),'Invalid login days (0–60)':int((~d.last_login_days.between(0,60)).sum()),'Invalid profile counts (1–5 integer)':int((~d.number_of_profiles.isin(range(1,6))).sum()),'Invalid churn codes':int((~d.churned.isin([0,1])).sum()),'Plan fee mismatches':int((~np.isclose(d.monthly_fee,d.subscription_type.map({'Basic':8.99,'Standard':13.99,'Premium':17.99}))).sum()),'Daily watch values above 24 (if hours)':int((d.avg_watch_time_per_day>24).sum()),'Daily vs monthly mismatch (>0.02 hours/day, assuming 30 days)':int((abs(d.avg_watch_time_per_day-d.watch_hours/30)>0.02).sum())}

def main():
    d=load(); st.title('Customer churn & retention analysis'); st.caption('Descriptive analysis of a Kaggle sample; not verified Netflix operating data or a prediction tool.')
    f=d.copy()
    for g,label in [('subscription_type','Plan'),('Age group','Age'),('payment_method','Payment method'),('Inactivity group','Login inactivity')]:
        options=list(d[g].dropna().unique()); selected=st.sidebar.multiselect(label,options,default=options); f=f[f[g].isin(selected)]
    if f.empty: st.warning('No accounts match these filters.'); return
    cols=st.columns(4)
    for c,l,v in zip(cols,['Accounts','Canceled','Churn rate','Monthly fees associated with churn'],[f'{len(f):,}',f'{f.churned.sum():,}',f'{f.churned.mean():.1%}',f'${f["Fee associated with churn"].sum():,.2f}']): c.metric(l,v)
    st.caption('Fee total is an illustrative monthly amount, not realized loss or forecast. All charts use the selected accounts unless stated.')
    tabs=st.tabs(['Engagement','Customer segments','Revenue','Methodology'])
    def chart(g):
        a=summary(f,g); a['plus']=a.upper-a.rate; a['minus']=a.rate-a.lower; a[g]=a[g].astype(str)
        fig=px.bar(a,x=g,y='rate',error_y='plus',error_y_minus='minus',hover_data=['accounts','canceled'],labels={'rate':'Churn rate (%)'},color_discrete_sequence=['#217781']); fig.update_yaxes(range=[0,105]); st.plotly_chart(fig,use_container_width=True); st.dataframe(a[[g,'accounts','canceled','rate','lower','upper']],hide_index=True)
    with tabs[0]:
        chart('Viewing group'); chart('Inactivity group')
        ff=f.assign(Status=f.churned.map({0:'Retained',1:'Canceled'})); st.plotly_chart(px.box(ff,x='Status',y='watch_hours',points=False),use_container_width=True)
        st.plotly_chart(px.box(ff,x='Status',y='avg_watch_time_per_day',points=False),use_container_width=True); st.warning('Daily watch time is shown as recorded; units and consistency are unverified. Do not interpret as reliable hours/day.')
        h=f.pivot_table(index='Inactivity group',columns='Viewing group',values='churned',aggfunc='mean',observed=True)*100; st.plotly_chart(px.imshow(h,text_auto='.1f',zmin=0,zmax=100,labels={'color':'Churn %'}),use_container_width=True)
        st.caption('Heatmap cell sizes'); st.dataframe(pd.crosstab(f['Inactivity group'],f['Viewing group']))
    with tabs[1]:
        for g in ['subscription_type','Age group','payment_method','number_of_profiles']: chart(g)
        st.subheader('Association strength'); st.dataframe(associations(f),hide_index=True); st.caption('Unadjusted exploratory chi-square tests; expected counts below 5 weaken approximation. Cramér V is not causal; bins affect rankings. No multiple-testing adjustment.')
    with tabs[2]:
        a=summary(f,'subscription_type'); st.plotly_chart(px.bar(a,x='subscription_type',y='fee',labels={'fee':'Monthly fees ($)'}),use_container_width=True); st.dataframe(a[['subscription_type','accounts','canceled','fee']],hide_index=True)
        st.subheader('Active accounts for further investigation'); active=f[f.churned==0]; st.dataframe(active.groupby(['subscription_type','Inactivity group'],observed=True).agg(accounts=('churned','size'),monthly_fees=('monthly_fee','sum')).reset_index(),hide_index=True)
    with tabs[3]:
        st.write('Full dataset quality checks (not filtered)'); st.dataframe(pd.DataFrame(list(checks(d).items()),columns=['Check','Flagged records/cells']),hide_index=True)
        st.write('Original records retained. Age bins: 18–29, 30–39, 40–49, 50–59, 60–70. Viewing bins: 0–5, >5–10, >10–20, >20 hours. Login bins: 0–10, 11–20, 21–30, 31–40, 41–50, 51–60 days. Daily watch time excluded from association rankings due to uncertain units. Churn rate = canceled / accounts; fee total = sum of monthly fees for canceled accounts. Wilson 95% intervals assume independent sampling; representativeness is unknown. No cancellation dates or reasons are available. Associations may reflect behavior after cancellation.')
if __name__=='__main__': main()
