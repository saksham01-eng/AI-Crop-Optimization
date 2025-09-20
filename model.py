import os
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor 
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error 
import joblib  


# path
DATA_PATH = "data/sample_crop_yield_dataset_with_location.csv"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)




# /model
df = pd.read_csv('model/data/sample_crop_yield_dataset_with_location.csv')
df.head()

df = df.dropna(subset=["yield_quintals_per_acre" ])


#
categorical_cols = ["soil_type", "crop", "location"]
numerical_cols = ["rainfall_mm", "fertilizer_kg_per_ha"]

# 
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoded_cats = encoder.fit_transform(df[categorical_cols])

# Create feature dataframe
encoded_cat_df = pd.DataFrame(
    encoded_cats, 
    columns=encoder.get_feature_names_out(categorical_cols)
)

x= pd.concat([encoded_cat_df, df[numerical_cols].reset_index(drop=True)], axis=1)
y = df["yield_quintals_per_acre"]

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size = 0.2, random_state=42)


model  = RandomForestRegressor( n_estimators = 100,max_depth= 10, random_state = 42,n_jobs=-1)
model.fit(x_train,y_train)
prediction = model.predict(x_test)
mea = mean_absolute_error(y_test,prediction)
mse = mean_squared_error(y_test,prediction)
r2 = r2_score(y_test, prediction)

print("Mean Absolute Error:", mea)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)  




joblib.dump(model, os.path.join(MODEL_DIR, "yield_model.pkl"))
joblib.dump(encoder, os.path.join(MODEL_DIR, "onehot_encoder.pkl"))
joblib.dump(x.columns.tolist(), os.path.join(MODEL_DIR, "feature_order.pkl"))