import pandas as pd 
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
import joblib 
import numpy as np 

df = pd.DataFrame({
    'age':[22,45,np.nan,35],
    'fare':[7.35,52.34,8.05,53.1],
    'gender':['female','male','male','female'],
    'survived':[0,1,1,0]
})

#Features
X = df.drop('survived',axis=1)
y = df['survived']

#column types
num_features = ['age','fare']
cat_features = ['gender']

#Pipelines
num_pipeline = Pipeline([
('impute',SimpleImputer(strategy='mean')),
('scaler',StandardScaler())
])

cat_pipeline = Pipeline([
    ('encoder',OneHotEncoder())
])

#combine pipelines with ColumnTransformer
preprocessor = ColumnTransformer([
    ('num',num_pipeline,num_features),
    ('cat',cat_pipeline,cat_features)
])


full_pipeline = Pipeline([
    ('preprocessor',preprocessor),
    ('classiefier',LogisticRegression())
])

full_pipeline.fit(X,y)

# #prediction
# pred = full_pipeline.predict(X)
# print(pred)

#save
joblib.dump(full_pipeline,'titanic_pipeline.pkl')




