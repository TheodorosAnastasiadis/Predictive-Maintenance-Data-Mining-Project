import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier , export_text
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
#Prin trexoume tous algorithmous exorixis dedomenon prepei na
# xorisoume ta dedomena pou tha parei o algorithmos gia na kanei train kai auta pou tha kanei test
# dedomena gia train = 80%, dedomena gia test = 20%
# Kanoume Kanonikopoihsh wste h strofes (RPM) kai ropi (Nm) na exouan to idio varos
# xrhshmopoioume to SMOTE gia thn exisorrophsh twn spaniwn vlavwn
df = pd.read_csv('ai4i2020_cleaned.csv')
# X = dedomena aisthitiron Y = Swsti apantisi
x = df.drop(columns=['Target_Part'])
y = df['Target_Part']

#demomena gia ekpaideusi tou algorithmou
x_train, x_test, y_train, y_test = train_test_split(
        x,y, test_size= 0.2, random_state=42, stratify=y
)
#Kanonikopoihsh
scale = StandardScaler()
scaledX_train_TRAIN = scale.fit_transform(x_train)
scaledX_TEST = scale.transform(x_test)

#smote
smote = SMOTE(random_state=42)
smoteXtrain, smoteYtrain = smote._fit_resample(scaledX_train_TRAIN, y_train)
