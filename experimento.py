"""Estudo piloto reproduzível. Dados públicos UCI CC BY 4.0 e dados sintéticos.
Executar: python experimento.py [--arquivo CSV] [--reextrair]
"""
from pathlib import Path
import argparse, csv, hashlib, json, time, platform, urllib.request, zipfile, tarfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import precision_score,recall_score,f1_score,hamming_loss,accuracy_score,average_precision_score
BASE=Path(__file__).resolve().parent
D=BASE/'dados'; R=BASE/'resultados'
D.mkdir(exist_ok=True); R.mkdir(exist_ok=True)
SEED=42; K=50
URL='https://archive.ics.uci.edu/static/public/216/amazon+access+samples.zip'
FEATURES=['PERSON_BUSINESS_TITLE','PERSON_COMPANY','PERSON_DEPTNAME','PERSON_JOB_CODE','PERSON_JOB_FAMILY','PERSON_LOCATION','PERSON_ROLLUP_1','PERSON_ROLLUP_2','PERSON_ROLLUP_3']
def download():
    z=D/'amazon.zip'
    if not z.exists(): urllib.request.urlretrieve(URL,z)
    with zipfile.ZipFile(z) as f:
        tgz=next(n for n in f.namelist() if n.endswith('.tgz'))
        with f.open(tgz) as src, (D/'amazon.tgz').open('wb') as out:
            import shutil
            shutil.copyfileobj(src,out)
    with tarfile.open(D/'amazon.tgz','r:gz') as f:
        member=next(m for m in f if m.name.endswith('samples-2.0.csv') and 'history' not in m.name)
        with f.extractfile(member) as src, (D/'amazon.csv').open('wb') as out:
            import shutil
            shutil.copyfileobj(src,out)
    return D/'amazon.csv'
def extract(path):
    rng=np.random.default_rng(SEED)
    rows=[]; labels=[]
    with open(path,'rb') as f:
        h=next(f).decode().strip().split(',')
        perm=[i for i,s in enumerate(h) if s.startswith('PERMGROUP_')]
        fi=[h.index(x) for x in ['PERSON_ID']+FEATURES]
        assert perm==list(range(perm[0],perm[-1]+1))
        # Bernoulli amostra independente dos atributos e das permissões
        n=0
        for line in f:
            n+=1
            if rng.random()>=1/3: continue
            x=line.replace(b'"',b'').split(b',',max(fi)+1)
            if len(x)<=max(fi): raise ValueError(f'Linha inválida {n}')
            vals=np.asarray(x[perm[0]:perm[-1]+1],dtype=np.uint8)
            if not np.isin(vals,[0,1]).all(): raise ValueError('Grupo não binário')
            rows.append([x[i].decode().strip() for i in fi]); labels.append(vals)
    data=pd.DataFrame(rows,columns=['PERSON_ID']+FEATURES)
    assert data.PERSON_ID.is_unique
    y=np.stack(labels)
    names=np.array([h[i] for i in perm])
    tr,rest=train_test_split(np.arange(len(data)),test_size=.4,random_state=SEED)
    va,te=train_test_split(rest,test_size=.5,random_state=SEED)
    chosen=np.argsort(-y[tr].sum(0).astype(np.int64),kind='stable')[:K]
    reduced=pd.concat([data,pd.DataFrame(y[:,chosen],columns=names[chosen])],axis=1)
    reduced['split']='train';reduced.loc[va,'split']='validation';reduced.loc[te,'split']='test'
    reduced.to_csv(D/'amazon_reduzida.csv',index=False)
    meta={'linhas_origem':n,'colunas_origem':len(h),'grupos_origem':len(perm),'amostra':len(data),'sha256_amostra':hashlib.sha256((D/'amazon_reduzida.csv').read_bytes()).hexdigest(),'cobertura_grupos_treino':float(y[tr][:,chosen].sum()/y[tr].sum()),'fonte':URL,'licenca':'CC BY 4.0'}
    (D/'amazon_metadados.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print('EXTRAÇÃO',meta,flush=True)
    return reduced
def synth():
    rng=np.random.default_rng(SEED);n=6000
    names=[f'P{i:02d}' for i in range(K)]
    dept=rng.integers(0,12,n);cargo=rng.integers(0,5,n);unit=rng.integers(0,8,n); company=rng.integers(0,3,n)
    X=pd.DataFrame({'departamento':dept,'cargo':cargo,'unidade':unit,'empresa':company}).astype(str)
    # Política independente do modelo: comuns, departamento, cargo, unidade, interação.
    clean=np.zeros((n,K),dtype=np.uint8);clean[:,:3]=1
    for i in range(n):
        clean[i,3+dept[i]*2:5+dept[i]*2]=1
        clean[i,27+cargo[i]*2:29+cargo[i]*2]=1
        clean[i,37+unit[i]%5]=1
        clean[i,42+(dept[i]+cargo[i]+company[i])%8]=1
    # Exceção legítima individual não explicada por atributos.
    ix=rng.choice(n,size=n//20,replace=False)
    for i in ix: clean[i,rng.choice(np.flatnonzero(clean[i]==0))]=1
    tr,rest=train_test_split(np.arange(n),test_size=.4,random_state=SEED)
    va,te=train_test_split(rest,test_size=.5,random_state=SEED)
    df=pd.concat([X,pd.DataFrame(clean,columns=names)],axis=1)
    df['split']='train';df.loc[va,'split']='validation';df.loc[te,'split']='test'
    df.to_csv(D/'sintetico_referencia.csv',index=False)
    return df,list(X),names
def scores(model,X):
    p=model.predict_proba(X)
    if isinstance(p,list):
        return np.column_stack([a[:,list(c).index(1)] if 1 in c else np.zeros(len(a)) for a,c in zip(p,model.classes_)])
    return p[:,1,None]
def metrics(y,p):
    return dict(precision=precision_score(y,p,average='micro',zero_division=0),recall=recall_score(y,p,average='micro',zero_division=0),f1_micro=f1_score(y,p,average='micro',zero_division=0),f1_macro=f1_score(y,p,average='macro',zero_division=0),hamming=hamming_loss(y,p),exact_match=accuracy_score(y,p),FP=int(((y==0)&(p==1)).sum()),FN=int(((y==1)&(p==0)).sum()),TP=int(((y==1)&(p==1)).sum()),TN=int(((y==0)&(p==0)).sum()))
def baseline(x,y,features):
    # frequência por cargo+departamento; fallback por cargo e frequência global
    fields=features[:2] if 'PERSON_ID' not in x else features[:2]
    if 'PERSON_JOB_CODE' in features: fields=['PERSON_JOB_CODE','PERSON_DEPTNAME']
    elif 'cargo' in features: fields=['cargo','departamento']
    df=pd.DataFrame(y)
    groups={}
    for f in [fields,fields[:1]]:
        keys=x[f].astype(str).agg('|'.join,axis=1)
        groups[len(f)]=df.groupby(keys.reset_index(drop=True)).mean().to_dict('index')
        groups[len(f)]={k:np.array(list(v.values())) for k,v in groups[len(f)].items()}
    overall=y.mean(0)
    def pred(z):
        k1=z[fields].astype(str).agg('|'.join,axis=1)
        k2=z[fields[:1]].astype(str).agg('|'.join,axis=1)
        return np.stack([groups[2].get(a,groups[1].get(b,overall)) for a,b in zip(k1,k2)])
    return pred
def evaluate(df,features,names,scenario,noise=(0,0)):
    X=df[features].astype(str);Y=df[names].to_numpy(dtype=np.uint8)
    tr=np.flatnonzero(df.split=='train');va=np.flatnonzero(df.split=='validation');te=np.flatnonzero(df.split=='test')
    ytr=Y[tr].copy(); rng=np.random.default_rng(SEED+1)
    drops=(ytr==1)&(rng.random(ytr.shape)<noise[0]);adds=(ytr==0)&(rng.random(ytr.shape)<noise[1])
    ytr[drops]=0;ytr[adds]=1
    enc=OneHotEncoder(handle_unknown='ignore',dtype=np.float32)
    a=enc.fit_transform(X.iloc[tr]);b=enc.transform(X.iloc[va]);c=enc.transform(X.iloc[te])
    rows=[]; predictions={}
    for modelname,model in [('Frequência',None),('Árvore',DecisionTreeClassifier(max_depth=18,min_samples_leaf=5,random_state=SEED)),('Random Forest',RandomForestClassifier(n_estimators=40,max_depth=20,min_samples_leaf=3,max_features='sqrt',random_state=SEED,n_jobs=4)),('KNN',KNeighborsClassifier(n_neighbors=15,metric='euclidean',algorithm='brute',n_jobs=4))]:
        t=time.perf_counter()
        if model is None:
            pred=baseline(X.iloc[tr],ytr,features);fit=time.perf_counter()-t
            t=time.perf_counter();pv=pred(X.iloc[va]);pt=pred(X.iloc[te])
        else:
            model.fit(a,ytr);fit=time.perf_counter()-t
            t=time.perf_counter();pv=scores(model,b);pt=scores(model,c)
        infer=time.perf_counter()-t
        grid=np.arange(.1,.91,.1)
        fs=[f1_score(Y[va],pv>=v,average='micro',zero_division=0) for v in grid]
        threshold=float(grid[np.argmax(fs)])
        yhat=pt>=threshold
        row=dict(cenario=scenario,modelo=modelname,n_train=len(tr),n_val=len(va),n_test=len(te),limiar=round(threshold,2),f1_validacao=max(fs),fit_s=fit,infer_s=infer,removidas=int(drops.sum()),adicionadas=int(adds.sum()),densidade=float(Y[te].mean()),**metrics(Y[te],yhat))
        rows.append(row);predictions[modelname]=(pt,yhat)
        print(scenario,modelname,round(row['f1_micro'],4),round(row['precision'],4),round(row['recall'],4),flush=True)
    # Escolha pelo conjunto de validação; nunca pelo teste.
    winner=max(rows,key=lambda r:r['f1_validacao'])['modelo']
    pt,yhat=predictions[winner]
    if scenario=='Real':
        profile=X.iloc[te].reset_index(drop=True).copy()
        profile['perfil_id']=['TESTE%05d'%i for i in range(len(te))]
        out=pd.concat([profile,pd.DataFrame(yhat.astype(int),columns=names)],axis=1)
        # Perfis únicos com lista de recomendações e suporte no teste.
        out=out.drop(columns='perfil_id')
        mat=out.groupby(features,as_index=False).agg({n:'max' for n in names})
        mat['suporte_teste']=out.groupby(features).size().to_numpy()
        mat.to_csv(R/'matriz_recomendada_real.csv',index=False)
        pd.DataFrame({'permissao':names,'observada':Y[te].sum(0),'recomendada':yhat.sum(0)}).to_csv(R/'comparacao_permissoes.csv',index=False)
        pd.DataFrame(pt,columns=names).to_csv(R/'escores_teste_real.csv',index=False)
        pd.DataFrame({'modelo_selecionado':[winner]}).to_csv(R/'modelo_selecionado.csv',index=False)
    return rows
def plot(results):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#8f9da9','#218b8d','#174e72','#d98a48']
    for scenario,stem in [('Real','real'),('Sintético limpo','limpo'),('Sintético ruído','ruido')]:
        x=results[results.cenario==scenario];fig,ax=plt.subplots(figsize=(8,3.2))
        bars=ax.bar(x.modelo,x.f1_micro,color=colors,width=.60)
        ax.set_ylim(0,1.08);ax.set_ylabel('F1 micro');ax.bar_label(bars,labels=[f'{v:.3f}' for v in x.f1_micro],padding=4)
        ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True);fig.tight_layout();fig.savefig(R/f'f1_{stem}.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.5))
    x=results[results.cenario=='Real']; pos=np.arange(len(x));w=.24
    for j,(col,label,color) in enumerate([('precision','Precisão','#174e72'),('recall','Revocação','#218b8d'),('f1_micro','F1 micro','#d98a48')]):
        ax.bar(pos+(j-1)*w,x[col],w,label=label,color=color)
    ax.set_xticks(pos,x.modelo);ax.set_ylim(0,1);ax.legend(ncol=3,loc='upper center');ax.set_ylabel('Métrica');ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(R/'metricas_real.png',dpi=180);plt.close(fig)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arquivo',type=Path);ap.add_argument('--reextrair',action='store_true');args=ap.parse_args()
    if args.reextrair or not (D/'amazon_reduzida.csv').exists(): real=extract(args.arquivo or download())
    else: real=pd.read_csv(D/'amazon_reduzida.csv',dtype={'PERSON_ID':str,**{f:str for f in FEATURES}})
    names=[c for c in real if c.startswith('PERMGROUP_')]
    synthetic,features,snames=synth()
    rows=evaluate(real,FEATURES,names,'Real')
    rows+=evaluate(synthetic,features,snames,'Sintético limpo')
    rows+=evaluate(synthetic,features,snames,'Sintético ruído',(.15,.025))
    results=pd.DataFrame(rows);results.to_csv(R/'metricas.csv',index=False);plot(results)
    (R/'ambiente.json').write_text(json.dumps({'python':platform.python_version(),'scikit-learn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__,'semente':SEED},indent=2))
    print(results.to_string(index=False))
if __name__=='__main__':main()
