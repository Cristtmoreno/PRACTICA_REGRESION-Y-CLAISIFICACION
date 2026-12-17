from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay, ConfusionMatrixDisplay
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.inspection import permutation_importance
import joblib
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'dataset_estudiantes.csv'
if not DATA.exists():
    raise FileNotFoundError('Coloca dataset_estudiantes.csv junto a este script.')
df=pd.read_csv(DATA)
cols=['horas_estudio_semanal','nota_anterior','tasa_asistencia','horas_sueno','edad','nivel_dificultad','tiene_tutor','horario_estudio_preferido','estilo_aprendizaje','nota_final','aprobado']
assert all(c in df for c in cols), 'Faltan columnas obligatorias'
df=df[cols].copy()
for c in ['horas_estudio_semanal','nota_anterior','tasa_asistencia','horas_sueno','edad','nota_final','aprobado']:
    df[c]=pd.to_numeric(df[c],errors='coerce')
for c in ['nivel_dificultad','tiene_tutor','horario_estudio_preferido','estilo_aprendizaje']:
    df[c]=df[c].astype('string').str.strip().replace('',pd.NA).astype(object).where(lambda s: s.notna(), np.nan)
initial=len(df)
df=df.drop_duplicates().dropna(subset=['nota_final','aprobado'])
assert ((df.nota_final>=0)&(df.nota_final<=100)).all()
assert (df.aprobado==df.nota_final.ge(60).astype(int)).all(), 'La etiqueta aprobado no coincide con nota_final >= 60'
num=['horas_estudio_semanal','nota_anterior','tasa_asistencia','horas_sueno','edad']
cat=['nivel_dificultad','tiene_tutor','horario_estudio_preferido','estilo_aprendizaje']
X=df[num+cat]; yr=df.nota_final; yc=df.aprobado.astype(int)
indices_train,indices_test=train_test_split(np.arange(len(df)),test_size=.2,random_state=42,stratify=yc)
Xtr,Xte=X.iloc[indices_train],X.iloc[indices_test]
yrtr,yrte=yr.iloc[indices_train],yr.iloc[indices_test]
yctr,ycte=yc.iloc[indices_train],yc.iloc[indices_test]
def preprocessor():
    return ColumnTransformer([('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),num),('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat)])
reg=Pipeline([('preprocess',preprocessor()),('model',LinearRegression())])
clf=Pipeline([('preprocess',preprocessor()),('model',LogisticRegression(max_iter=3000,class_weight='balanced',random_state=42))])
reg.fit(Xtr,yrtr);clf.fit(Xtr,yctr)
pr=np.clip(reg.predict(Xte),0,100);pc=clf.predict(Xte);prob=clf.predict_proba(Xte)[:,1]
base_reg=DummyRegressor(strategy='mean').fit(Xtr,yrtr)
base_clf=DummyClassifier(strategy='most_frequent').fit(Xtr,yctr)
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
cvreg=cross_validate(Pipeline([('preprocess',preprocessor()),('model',LinearRegression())]),Xtr,yrtr,cv=cv.split(Xtr,yctr),scoring={'mae':'neg_mean_absolute_error','r2':'r2'})
cvclf=cross_validate(Pipeline([('preprocess',preprocessor()),('model',LogisticRegression(max_iter=3000,class_weight='balanced',random_state=42))]),Xtr,yctr,cv=cv,scoring={'f1':'f1','roc_auc':'roc_auc','balanced_accuracy':'balanced_accuracy'})
metrics={'filas_originales':initial,'filas_analizadas':len(df),'duplicados_eliminados':initial-len(df),'faltantes_por_columna':{k:int(v) for k,v in df.isna().sum().items()},'aprobados':int(yc.sum()),'suspensos':int((1-yc).sum()),'nota_media':float(yr.mean()),'nota_mediana':float(yr.median()),'train':len(Xtr),'test':len(Xte),'regresion':{'MAE':float(mean_absolute_error(yrte,pr)),'RMSE':float(np.sqrt(mean_squared_error(yrte,pr))),'R2':float(r2_score(yrte,pr)),'MAE_baseline':float(mean_absolute_error(yrte,base_reg.predict(Xte))),'cv_MAE_media':float(-cvreg['test_mae'].mean()),'cv_MAE_desv':float(cvreg['test_mae'].std()),'cv_R2_media':float(cvreg['test_r2'].mean())},'clasificacion':{'accuracy':float(accuracy_score(ycte,pc)),'precision':float(precision_score(ycte,pc,zero_division=0)),'recall':float(recall_score(ycte,pc,zero_division=0)),'F1':float(f1_score(ycte,pc,zero_division=0)),'ROC_AUC':float(roc_auc_score(ycte,prob)),'accuracy_baseline':float(accuracy_score(ycte,base_clf.predict(Xte))),'matriz_confusion':confusion_matrix(ycte,pc).tolist(),'cv_F1_media':float(cvclf['test_f1'].mean()),'cv_AUC_media':float(cvclf['test_roc_auc'].mean()),'cv_balanced_accuracy_media':float(cvclf['test_balanced_accuracy'].mean())}}
(ROOT/'resultados_metricas.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')
pd.DataFrame({'nota_real':yrte.to_numpy(),'nota_predicha':pr,'aprobado_real':ycte.to_numpy(),'aprobado_predicho':pc,'probabilidad_aprobado':prob},index=Xte.index).rename_axis('fila_original').to_csv(ROOT/'predicciones_test.csv',index=True)
fig,axs=plt.subplots(2,2,figsize=(12,9));axs[0,0].hist(yr,bins=24,color='#168c70');axs[0,0].set(title='Distribución de nota final',xlabel='Nota final',ylabel='Estudiantes');axs[0,1].scatter(df.horas_estudio_semanal,yr,alpha=.3,s=12);axs[0,1].set(title='Horas de estudio y nota final',xlabel='Horas semanales',ylabel='Nota final');axs[1,0].scatter(df.tasa_asistencia,yr,alpha=.3,s=12);axs[1,0].set(title='Asistencia y nota final',xlabel='Asistencia (%)',ylabel='Nota final');corr=df[num+['nota_final']].corr();im=axs[1,1].imshow(corr,cmap='BrBG',vmin=-1,vmax=1);axs[1,1].set_xticks(range(len(corr)),corr.columns,rotation=60,ha='right');axs[1,1].set_yticks(range(len(corr)),corr.columns);axs[1,1].set_title('Correlaciones');fig.colorbar(im,ax=axs[1,1],fraction=.045);fig.tight_layout();fig.savefig(ROOT/'graficos_eda.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(12,9));axs[0,0].scatter(yrte,pr,alpha=.55,s=18);axs[0,0].plot([0,100],[0,100],'k--');axs[0,0].set(title='Notas reales frente a predichas',xlabel='Real',ylabel='Predicha');axs[0,1].scatter(pr,yrte-pr,alpha=.5,s=18);axs[0,1].axhline(0,color='black',ls='--');axs[0,1].set(title='Residuos',xlabel='Nota predicha',ylabel='Real - predicha');ConfusionMatrixDisplay.from_predictions(ycte,pc,ax=axs[1,0],colorbar=False);axs[1,0].set_title('Matriz de confusión');RocCurveDisplay.from_predictions(ycte,prob,ax=axs[1,1]);axs[1,1].set_title('Curva ROC');fig.tight_layout();fig.savefig(ROOT/'graficos_modelos.png',dpi=160);plt.close(fig)
imp=permutation_importance(reg,Xte,yrte,n_repeats=15,random_state=42,scoring='neg_mean_absolute_error')
impdf=pd.DataFrame({'variable':X.columns,'aumento_MAE_al_permutar':imp.importances_mean,'desviacion':imp.importances_std}).sort_values('aumento_MAE_al_permutar',ascending=False)
impdf.to_csv(ROOT/'importancia_variables.csv',index=False)
joblib.dump(reg,ROOT/'modelo_regresion.joblib');joblib.dump(clf,ROOT/'modelo_clasificacion.joblib')
print(json.dumps(metrics,indent=2,ensure_ascii=False))
